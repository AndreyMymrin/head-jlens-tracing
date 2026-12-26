"""Verify and summarize the role study. Only the standard library and NumPy are required."""

import csv
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def expected(plan, selection):
    want = {k: Counter() for k in plan["logs"]}
    n = 7 + 2 * len(selection["basis"]) + 2 + 2 + int("empirical" in selection["basis"])
    for j in plan["jobs"]:
        stage, rel, w, b = j["stage"], j["rel"], j["world"], j["side"]
        key = stage, rel, w, b
        if not plan["stats"][rel + "_test"]["passed"]:
            raise ValueError("Failed behavioral gate")
        if stage in ("dev_d", "dev_roles", "d", "roles"):
            want["features"][key] = 1
        if stage in ("short", "long"):
            want["position"][key] = 34
        if stage in ("c", "d"):
            want["opposition"][key] = 26
        if stage == "d":
            want["boundary"][key] = 30
            want["replicate"][key] = 34
            want["norms"][key] = 1
            want["spaces"][key] = 2 + 2 * n * len(plan["doses"])
            want["matched"][key] = 34 + sum(
                len(v) for v in selection["ranks"].values()
            ) * len(plan["budgets"])
            if w in plan["worlds"]["remap"]:
                want["remap"][stage, "R", w, b] = n + 2
    return want


def save(root, name, rows):
    if not rows:
        return
    with (root / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(rows):
    byworld = defaultdict(list)
    for w, v in rows:
        byworld[w].append(v)
    x = np.array([np.mean(g) for g in byworld.values()])
    if not len(x):
        return (None, None, None)
    sample = np.random.default_rng(721).choice(x, (2000, len(x))).mean(1)
    return (x.mean(), *np.quantile(sample, [0.025, 0.975]))


def interpret(root, rows, selection):
    held = [r for r in rows if r["stage"] == "roles"]
    summary = []
    for k, v in selection["models"].items():
        if not held:
            break
        hits = [(r["world"], r["predictions"][k] == r["rel"]) for r in held]
        acc, lo, hi = mean_ci(hits)
        fields = {
            a + "_" + b: sum(r["rel"] == a and r["predictions"][k] == b for r in held)
            for a in "GFE"
            for b in "GFE"
        }
        summary.append(
            dict(
                model=k,
                heads=str(v["heads"]),
                n=len(hits),
                accuracy=acc,
                lo=lo,
                hi=hi,
                **fields,
            )
        )
    save(root, "identification", summary)
    # Evaluate signed responses on each isolated contrast, without fitting a classifier.
    profile = []
    for rel in ("G", "F", "E", "D"):
        sub = [r for r in rows if r["rel"] == rel and r["stage"] in ("roles", "d")]
        if not sub:
            continue
        z = np.array([r["features"] for r in sub])
        for p, position in enumerate(("query", "last")):
            for h in range(16):
                for c, concept in enumerate(("letter", "object", "color")):
                    vals = z[:, p, h, c]
                    profile.append(
                        {
                            "rel": rel,
                            "position": position,
                            "head": h,
                            "concept": concept,
                            "n": len(vals),
                            "pooled": vals.mean(),
                            "positive": int((vals > 0).sum()),
                            "same": z[:, p, h, c + 3].mean(),
                            "future": z[:, p, h, c + 6].mean(),
                        }
                    )
    save(root, "roles", profile)


def summarize(name, rows):
    refs = {
        "boundary": "joint",
        "replicate": "query",
        "spaces": "query",
        "opposition": "query",
        "matched": "query",
        "remap": "native_query",
        "position": "query_swap",
    }

    def key(r):
        return r["rel"], r["world"], r["side"]

    baseline = {key(r): r for r in rows if r["mode"] == refs[name] and r["clean_ok"]}
    groups = defaultdict(list)
    for r in rows:
        if r["clean_ok"] and key(r) in baseline:
            groups[r["rel"], r["mode"]].append((r, baseline[key(r)]))
    for (rel, mode), pairs in groups.items():
        change, lo, hi = mean_ci(
            [(r["world"], b["shift"] - r["shift"]) for r, b in pairs]
        )

        def avg(field, pairs=pairs):
            return np.mean([r[field] for r, _ in pairs], axis=0)

        # The first index is L30H21, then L27H6. Also record independent natural-axis attenuation.
        probe = {}
        for i, head in enumerate(("L30H21", "L27H6")):
            for j, axis in enumerate(("pooled", "same", "future", "natural")):
                diff = [
                    (r["world"], b["probes"][i][j] - r["probes"][i][j])
                    for r, b in pairs
                ]
                probe[head + "_" + axis] = np.mean([v for _, v in diff])
                if name == "opposition":
                    center, ll, hh = mean_ci(diff)
                    probe[head + "_" + axis] = center
                    probe[head + "_" + axis + "_lo"] = ll
                    probe[head + "_" + axis + "_hi"] = hh
        yield dict(
            rel=rel,
            mode=mode,
            n=len(pairs),
            worlds=len({r["world"] for r, _ in pairs}),
            correct=sum(r["correct"] for r, _ in pairs),
            donor=sum(r["donor_hit"] for r, _ in pairs),
            reference_hits=sum(b["donor_hit"] for _, b in pairs),
            restored=sum(r["correct"] and b["donor_hit"] for r, b in pairs),
            reproduced=sum(r["donor_hit"] and b["donor_hit"] for r, b in pairs),
            mean_shift=avg("shift"),
            attenuation=change,
            lo=lo,
            hi=hi,
            fixed_qk=avg("fixed_shift"),
            total_qk=avg("qk_shift"),
            max_duplicate_error=max(abs(r["sham"]) for r, _ in pairs),
            **probe,
        )


def paired(root, name, rows):
    """Direction-matched contrasts, excluding failures of either same-batch clean check."""
    groups = defaultdict(dict)
    for r in rows:
        if r["clean_ok"]:
            groups[r["rel"], r["world"], r["side"]][r["mode"]] = r
    results = defaultdict(list)
    if name == "opposition":
        for (rel, w, _), v in groups.items():
            for pair in ("pair", "control"):
                labels = ["query", *(f"{pair}_{i}_reset" for i in range(3))]
                if not all(k in v for k in labels):
                    continue
                for field in ("shift", "probes"):
                    y, a, b, ab = [np.asarray(v[k][field]) for k in labels]
                    for ix in np.ndindex(y.shape):
                        metric = (
                            "margin"
                            if not ix
                            else ("L30H21", "L27H6")[ix[0]]
                            + "_"
                            + ("pooled", "same", "future", "natural")[ix[1]]
                        )
                        one, two, both = (y[ix] - a[ix], y[ix] - b[ix], y[ix] - ab[ix])
                        for measure, val in (
                            ("opposite", one * two < 0),
                            ("first_negative_second_positive", one < 0 < two),
                            ("interaction", both - one - two),
                        ):
                            results[rel, pair, metric, measure].append((w, float(val)))
    elif name == "position":
        for (rel, w, side), v in groups.items():
            if not rel.endswith("back"):
                continue
            front = groups.get((rel.replace("back", "front"), w, side), {})
            for layer, anchor in (("L15", "asked"), ("L17", "query")):
                ref = f"{layer}_{anchor}_target"
                for key in ("early", "query", "asked"):
                    compare = f"{layer}_{key}_target"
                    if compare == ref or not all(
                        k in v and k in front for k in (ref, compare)
                    ):
                        continue
                    for metric in ("fixed_shift", "shift", "donor_hit"):
                        back_gap = v[ref][metric] - v[compare][metric]
                        front_gap = front[ref][metric] - front[compare][metric]
                        results[rel, ref, metric, key + "_gap_change"].append(
                            (w, back_gap - front_gap)
                        )
    elif name == "replicate":
        for (rel, w, _), v in groups.items():
            if not all(k in v for k in ("query", "l23_7_reset", "legacy_7_reset")):
                continue
            for metric in ("shift", "correct"):
                if metric == "correct" and not v["query"]["donor_hit"]:
                    continue
                diff = v["l23_7_reset"][metric] - v["legacy_7_reset"][metric]
                results[rel, "l23_minus_legacy", metric, "reset"].append((w, diff))
    table = []
    for (rel, group, metric, measure), values in results.items():
        mid, lo, hi = mean_ci(values)
        table.append(
            {
                "rel": rel,
                "group": group,
                "metric": metric,
                "measure": measure,
                "n": len(values),
                "worlds": len({w for w, _ in values}),
                "estimate": mid,
                "lo": lo,
                "hi": hi,
            }
        )
    save(root, name + "_paired", table)


def report(root):
    def read(k):
        return json.loads((root / (k + ".json")).read_bytes())

    status = read("status")
    plan, selection = read("plan"), read("selection")
    recovered = status["status"] != "role_study_complete"
    if recovered:
        total = sum(not j["stage"].startswith("dev") for j in plan["jobs"])
        log = (root / "progress.log").read_text(encoding="utf8").strip()
        if not (
            total > 0
            and status["status"] == "tested"
            and status.get("done") == status.get("total") == total
            and log.endswith(" role_study_complete")
            and f"Role test {total}/{total} " in log
            and (root / "commit.txt").read_text().strip()
        ):
            raise ValueError("Run incomplete")
        print(
            "Stale tested status. Checking all records against the completed run log."
        )
    counts = expected(plan, selection)
    for name, want in counts.items():
        seen = set()
        actual = Counter()
        rows = []
        with (root / (name + ".jsonl")).open(encoding="utf8") as f:
            for line in f:
                v = json.loads(line)
                identity = v["stage"], v["rel"], v["world"], v["side"]
                uid = identity, v.get("mode")
                if uid in seen:
                    raise ValueError((name, uid))
                actual[identity] += 1
                seen.add(uid)
                rows.append(v)
        if actual != want:
            raise ValueError((name, actual - want, want - actual))
        print(name, len(rows) if rows else "SKIPPED")
        if name == "features":
            interpret(root, rows, selection)
        elif name == "norms":
            save(
                root,
                name,
                [
                    dict(world=r["world"], side=r["side"], vector=k, **val)
                    for r in rows
                    for k, val in r["vectors"].items()
                ],
            )
        else:
            save(root, name, list(summarize(name, rows)))
            if name in ("replicate", "opposition", "position"):
                paired(root, name, rows)
    if recovered:
        (root / "recovery.json").write_text(
            json.dumps(
                dict(
                    original=status,
                    completion="role_study_complete",
                    evidence="progress.log, commit.txt and all planned record counts verified",
                )
            ),
            encoding="utf8",
        )
    zipname = root.with_name(root.name + "-results.zip")
    with zipfile.ZipFile(zipname, "w", zipfile.ZIP_DEFLATED) as out:
        for path in sorted(root.iterdir()):
            if path.is_file():
                out.write(path, path.name)
    with zipfile.ZipFile(zipname) as z:
        if z.testzip() is not None:
            raise ValueError("Archive CRC failed")
    print("Report ready", zipname)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
