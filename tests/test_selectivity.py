from collections import defaultdict

import torch

from head_jlens_tracing.jlens import selectivity as s


def test_dual_panel():
    rows = s.panel()
    assert len(rows) == 864
    scenes = defaultdict(set)
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        assert a["pair"] == b["pair"] == i // 2
        assert a["answer"] != b["answer"]
        assert a["split"] == b["split"]
        if "letter" in a:
            for r in (a, b):
                assert r["answer"] == r[r["rel"]]
                scenes[r["world"]].add(r["question"].split("?")[0].rsplit(".", 1)[0])
    assert len(scenes) == 112 and all(len(v) == 1 for v in scenes.values())


def test_probe_and_axis():
    X = torch.eye(4)
    labels = list("abcd")
    probe, mean = s.fit_probe([(v, [k]) for v, k in zip(X, labels)], labels)
    assert torch.equal(mean, X)
    assert torch.equal((X @ probe.T).argmax(-1), torch.arange(4))


def test_backup_masks(monkeypatch):
    from types import SimpleNamespace

    x = torch.ones(1, 2, 16, 3)
    monkeypatch.setattr(
        s.c.cp, "forward", lambda *a: (None, None, {(27, "h"): x, (24, "m"): x})
    )
    monkeypatch.setattr(s.c.cp, "sequence", lambda a: None)
    monkeypatch.setattr(s.c, "get", lambda *a: torch.ones(2, 3))
    counts = []
    monkeypatch.setattr(
        s, "evaluate", lambda ctx, stage, cases: counts.append(len(cases))
    )
    ctx = SimpleNamespace(
        model=None,
        s=None,
        a={"world": 0},
        dest=[0, 1],
        rec=[{}],
        logs={"masks": lambda a: None},
    )
    s.backup(ctx, defaultdict(lambda: torch.zeros(2, 3)))
    assert counts == [384, 384]
