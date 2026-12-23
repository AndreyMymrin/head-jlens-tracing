"""Audit the chain archive, including post hoc frozen-set predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def audit(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    def records(name):
        with (root / (name + ".jsonl")).open(encoding="utf-8") as file:
            yield from map(json.loads, file)

    assert read("status")["status"] == "chain_complete"
    jobs = read("behavior")["jobs"]
    channels = list(records("channels"))
    assert [j["pair"] for j in jobs] == [j["pair"] for j in channels]
    by_pair = {r["pair"]: {} for r in channels}
    for r in records("effects"):
        modes = by_pair[r["pair"]]
        assert r["mode"] not in modes and np.isfinite(r["delta"])
        modes[r["mode"]] = r
    assert all(len(by_pair[t["pair"]]) == t["expected"] for t in channels)
    vectors = torch.load(root / "derivatives.pt", map_location="cpu", weights_only=True).numpy()
    assert vectors.shape == (len(jobs), 4, 12288) and np.isfinite(vectors).all()
    top = read("design")["top"]
    rng = np.random.default_rng(42)

    def estimate(x):
        samples = rng.choice(x, size=(10000, len(x))).mean(axis=1)
        return [float(x.mean()), *np.quantile(samples, [.025, .975]).tolist()]

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None

    result = {}
    for family in dict.fromkeys(j["rel"] for j in jobs):
        ix = [i for i, j in enumerate(jobs) if j["rel"] == family]
        panel = [by_pair[jobs[i]["pair"]] for i in ix]

        def field(mode, key="delta"):
            return np.array([p[mode][key] for p in panel])

        def score(mode, sites=(2, 3)):
            z = field(mode, "scores")[:, sites]
            return (z[:, :, 1] - z[:, :, 0]).mean(axis=1)

        def replay(suffix=""):
            return field("replay" + suffix) - field("no_m" + suffix)

        def sparse(sender):
            return score(sender) - score(sender + "_exclude")

        ll = field("replay", "ll") - field("no_m", "ll")
        response = score("replay") - score("no_m")
        fd = 2 * (score("fd1") - score("fd-1"))
        expected = np.array([channels[i]["fd_expected"] for i in ix])
        metrics = dict(n=len(ix), negative=int((response < 0).sum()),
                       C=estimate(response), D=estimate(replay()),
                       source=estimate(ll[:, 0]), donor=estimate(ll[:, 1]),
                       receiver=estimate(score("replay", (4,)) - score("no_m", (4,))),
                       receiver_minus_control=estimate(replay("_ctrl") - replay("_R")),
                       H23=estimate(score("only23") - score("no_m")),
                       H30=estimate(score("only30") - score("no_m")),
                       ablate_diff=estimate(field("ablate23") - field("ablate30")),
                       sender_diff=estimate(sparse("sender23h8") - sparse("sender23h0")),
                       fd_relative_median=float(np.median(abs(fd - expected) / expected)))
        content, h23, h30, da = vectors[ix].transpose(1, 0, 2)
        control = (h23 + h30) / 2
        for label, subset, reset in [("all", slice(None), "reset_all"), ("top", top, "reset128")]:
            def pred(weights):
                return (da[:, subset] * weights[:, subset]).sum(axis=1)

            observed = score("native") - score(reset)
            answer = field("native") - field(reset)
            prediction = pred(control)
            # Other pairs use different country contrasts as well as contexts.
            loo = pred((control.sum(axis=0) - control) / (len(panel) - 1))
            metrics[label] = dict(r=corr(prediction, observed), r_content=corr(pred(content), observed),
                                  r_loo=corr(loo, observed), r_answer=corr(prediction, answer),
                                  mae=float(abs(prediction - observed).mean()),
                                  loo_mae=float(abs(loo - observed).mean()))
        result[family] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
