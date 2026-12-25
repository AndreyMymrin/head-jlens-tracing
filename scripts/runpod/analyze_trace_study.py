"""Evaluate frozen receiver rankings on independent worlds (NumPy and SciPy)."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def auc(y, score):
    n = sum(y)
    if not n or n == len(y):
        return None
    return float(
        (rankdata(score)[np.asarray(y, dtype=bool)].sum() - n * (n + 1) / 2)
        / (n * (len(y) - n))
    )


def rho(x, y):
    a, b = rankdata(x), rankdata(y)
    if not np.ptp(a) or not np.ptp(b):
        return None
    return float(np.corrcoef(a, b)[0, 1])


def cluster(rows, feature):
    groups = defaultdict(list)
    for r in rows:
        groups[r["world"]].append(feature(r))
    return np.asarray([np.mean(v, axis=0) for v in groups.values()])


def estimate(y, pred, ids, ranking, k):
    order = np.array(ranking[:k])
    top = np.array(ids)[np.argsort(-y[ids], kind="stable")[:k]]
    important = y[ids] >= np.quantile(y[ids], 0.90)
    return {
        "k": k,
        "precision_at_k": len(set(order) & set(top)) / k,
        "recall_at_k": len(set(order) & set(top)) / k,
        "recall_decile": len(set(order) & set(np.asarray(ids)[important]))
        / sum(important),
        "lift": float(y[order].mean() / max(y[ids].mean(), 1e-12)),
        "spearman": rho(y[ids], pred[ids]),
        "auroc": auc(important, pred[ids]),
    }


def benchmark(plan, sel, records, draws):
    result = []
    sites = plan["sites"]
    scores = {k: np.asarray(v) for k, v in sel["scores"].items()}
    if not scores:
        return []
    pool = sel["attention_pool"]
    joint = np.zeros(len(sites))
    for name in ("qk", "pooled"):
        t = scores[name][pool]
        joint[pool] += (t - t.mean()) / max(t.std(), 1e-8)
    scores["qk_j"] = joint
    for rel, target in (
        ("D", "attenuation"),
        ("C", "object_attenuation"),
        ("D", "object_attenuation"),
    ):
        rows = [r for r in records if r["rel"] == rel]
        if not rows:
            continue
        values = cluster(rows, lambda r, field=target: np.abs(r[field]))
        y = values.mean(0)
        bands = (
            np.random.default_rng(819).multinomial(
                len(values), np.ones(len(values)) / len(values), size=draws
            )
            @ values
            / len(values)
        )
        for group, indices in (
            ("all", range(len(sites))),
            ("preterminal", [i for i, t in enumerate(sites) if t[0] < 31]),
            ("attention", pool),
            ("head", [i for i, t in enumerate(sites) if t[1] == "h"]),
            ("mlp", [i for i, t in enumerate(sites) if t[1] == "m"]),
        ):
            ids = [i for i in indices if target == "attenuation" or sites[i][0] < 30]
            for name, rank in sel["ranks"].items():
                if not set(ids).issubset(rank):
                    continue
                ranking = [i for i in rank if i in ids]
                for k in sorted(
                    {1, 3, 8, round(0.05 * len(ids)), round(0.1 * len(ids))}
                ):
                    if not 0 < k < len(ids):
                        continue
                    share = bands[:, ranking[:k]].mean(1) / np.maximum(
                        bands[:, ids].mean(1), 1e-12
                    )
                    result.append(
                        dict(
                            rel=rel,
                            target=target,
                            pool=group,
                            method=name,
                            n=len(ids),
                            worlds=len(values),
                            first=str(sites[ranking[0]]),
                            lift_lo=np.quantile(share, 0.025),
                            lift_hi=np.quantile(share, 0.975),
                            **estimate(y, scores[name], ids, ranking, k),
                        )
                    )
    return result


def incremental(rows, x, draws):
    """Exploratory logistic predictions. Keep both directions in the same fold."""
    from scipy.optimize import minimize
    from scipy.special import expit

    worlds, index = np.unique([r["world"] for r in rows], return_inverse=True)
    y = np.asarray([r["donor_hit"] for r in rows], float)
    if len(worlds) < 10 or len(np.unique(y)) != 2:
        return []
    folds = np.random.default_rng(515).permutation(len(worlds))[index] % 5
    predictions = []
    for features in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3, 4]):
        out = np.zeros(len(y))
        for i in range(5):
            train = folds != i
            xt = x[:, features]
            z = (xt - xt[train].mean(0)) / xt[train].std(0).clip(1e-8)
            z = np.column_stack([np.ones(len(y)), z])

            def loss(w, design=z[train], labels=y[train]):
                s = design @ w
                return (np.logaddexp(0, s) - labels * s).sum() + 0.5 * (w[1:] @ w[1:])

            fit = minimize(loss, np.zeros(z.shape[1]), method="L-BFGS-B")
            if not fit.success:
                raise ValueError(fit.message)
            out[~train] = expit(z[~train] @ fit.x)
        predictions.append(out)
    pred = np.array(predictions)
    # Bootstrap fixed out-of-fold scores, conditional on the fitted folds.
    rng = np.random.default_rng(111)
    byworld = [np.flatnonzero(index == i) for i in range(len(worlds))]
    samples = []
    for _ in range(draws):
        ids = np.concatenate(
            [byworld[j] for j in rng.integers(len(worlds), size=len(worlds))]
        )
        if y[ids].min() != y[ids].max():
            samples.append([auc(y[ids], p[ids]) for p in pred])
    samples = np.asarray(samples)
    result = []
    for i, k in enumerate(("margin", "margin_qk", "margin_qk_h0", "margin_qk_triple")):
        lo, hi = np.quantile(samples[:, i] - samples[:, 1], [0.025, 0.975])
        result.append(
            {
                "model": k,
                "auc": auc(y, pred[i]),
                "brier": np.mean((y - pred[i]) ** 2),
                "delta_vs_margin_qk_lo": lo,
                "delta_vs_margin_qk_hi": hi,
            }
        )
    return result


def analyze(root, draws=5000):
    def read(k):
        return json.loads((root / f"{k}.json").read_bytes())

    def records(k):
        with (root / f"{k}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def store(k, rows):
        if not rows:
            return
        with (root / f"{k}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    plan = read("plan")
    sel = read("selection")
    table = benchmark(plan, sel, list(records("benchmark")), draws)
    store("receiver_metrics", table)
    groups = defaultdict(list)
    for file in ("transfer", "subspace", "remap", "upstream", "circuit"):
        for r in records(file):
            if r["clean_ok"]:
                groups[file, r["rel"], r["mode"]].append(r)
    results = []
    for (file, rel, mode), rr in groups.items():
        switched = {
            r["source"]
            for r in groups.get(("circuit", rel, "query"), [])
            if r["donor_hit"]
        }
        on = [r for r in rr if r["source"] in switched]
        m = cluster(rr, lambda r: [r["shift"], r["donor_hit"], r["correct"]])
        draws_per_world = np.random.default_rng(729).multinomial(
            len(m), np.ones(len(m)) / len(m), size=draws
        )
        lo, hi = np.quantile(draws_per_world @ m / len(m), [0.025, 0.975], axis=0)
        results.append(
            {
                "file": file,
                "rel": rel,
                "mode": mode,
                "worlds": len(m),
                "directions": len(rr),
                "donor": sum(r["donor_hit"] for r in rr),
                "source": sum(r["correct"] for r in rr),
                "mean_shift": m[:, 0].mean(),
                "shift_lo": lo[0],
                "shift_hi": hi[0],
                "donor_lo": lo[1],
                "donor_hi": hi[1],
                "fixed_qk": np.mean([r["fixed_shift"] for r in rr]),
                "changed_qk": np.mean([r["qk_shift"] for r in rr]),
                "switched": len(on),
                "restored": sum(r["correct"] for r in on),
                "max_sham": max(abs(r["sham"]) for r in rr),
            }
        )
    store("generation_metrics", results)
    triple = [plan["read"].index([23, "h", i]) for i in (0, 9, 6)]
    rr = groups.get(("transfer", "D", "query"), [])
    if rr:
        labels = [r["donor_hit"] for r in rr]
        scores = np.array(
            [
                [r["base"], r["qk"][0], *[r["semantic"][i][1][2] for i in triple]]
                for r in rr
            ]
        )
        store("incremental", incremental(rr, scores, draws))
        print(
            "Descriptive AUROC (clean margin, QK, H0, H9, H6)",
            [auc(labels, x) for x in scores.T],
        )
    for rel, field in [("B", 1), ("C", 2), ("D", 2), ("F", 2), ("G", 1), ("H", 2)]:
        rr = groups.get(("transfer", rel, "query"), [])
        if not rr:
            continue
        x = np.array([[r["semantic"][i][1][field] for i in triple] for r in rr])
        print(rel, len(rr), "positive", (x > 0).sum(0), "mean", x.mean(0).round(3))
    print("Wrote", len(table), "rank rows and", len(results), "generation rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    analyze(args.root)
