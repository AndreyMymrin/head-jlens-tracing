import torch

from head_jlens_tracing.jlens import (
    binding_data as data,
)
from head_jlens_tracing.jlens import (
    binding_path as path,
)
from head_jlens_tracing.jlens import (
    binding_study as study,
)


def test_paired():
    for seed in range(50):
        a, b = [data.scene(seed, "source", i) for i in range(2)]
        assert (
            a["colors"] == b["colors"]
            and a["object"] == b["object"]
            and a["answer"] != b["answer"]
        )
        assert a["subjects"][:2] == b["subjects"][1::-1]
        for s in data.STYLES:
            a, b = [data.scene(seed, "F:" + s, i) for i in range(2)]
            assert a["object"] != b["object"] and a["answer"] == b["answer"]
            assert (a["object"][0] == b["object"][0]) == s.startswith("collision")
            if "digits" in s:
                assert all(x.isdigit() for x in a["letters"])
                other = data.scene(
                    seed,
                    "F:" + ("collision" if s.startswith("collision") else "neutral"),
                    0,
                )
                text = a["question"]
                for x, y in zip(a["letters"], other["letters"]):
                    text = text.replace(x, y)
                assert text == other["question"]
            if s in ("match", "cross", "neutral"):
                assert all(
                    (l == o[0].upper()) == (s == "match")
                    for l, o in zip(a["letters"], a["items"])
                )
            a, b = [data.scene(seed, "D:" + s, i) for i in range(2)]
            assert (
                a["answer"] != b["answer"]
                and a["question"].split("What")[0] == b["question"].split("What")[0]
            )


def test_schedule():
    rows = data.panel()
    assert len(rows) == 1312
    for r in rows:
        r["ok"] = True
    stats, _ = study.chain_data.qualify(rows)
    jobs = data.schedule(rows, stats)
    assert [len(v) for v in jobs.values()] == [32, 64, 288, 144]
    stats["D:neutral_test"]["passed"] = False
    assert all(
        rows[i]["rel"] != "D:neutral" for i in data.schedule(rows, stats)["test"]
    )


def test_select():
    names = ["L3H" + str(i) for i in range(12)]
    d = study.choose(
        [
            {
                "names": names,
                "rel": "source",
                "j": list(range(12)),
                "qk": list(reversed(range(12))),
            }
        ]
    )["source"]
    assert d["j"] == names[::-1][:4] and d["qk"] == names[:4]
    assert set(d["j"]).isdisjoint(d["j_low"])


def test_path():
    x = torch.randn(2, 3, 5)
    axis = torch.randn(3, 5)
    z = path.projection(x, axis)
    torch.testing.assert_close(path.projection(z, axis), z)
    torch.testing.assert_close(path.projection(x, axis * 0), x * 0)
    r = object.__new__(path.Path)
    r.dest = [3, 4]
    r.src = [0, 1]
    r.att = type("Att", (), {"scaling": 1.0})()
    q, k, v, g = torch.randn(4, 2, 3, 5, 6)
    y, s = r.out([q, k, v, g])
    v[:, :, 4] += 100
    yy, ss = r.out([q, k, v, g])
    torch.testing.assert_close(y[:, 0], yy[:, 0])
    torch.testing.assert_close(s, ss)


def test_short_mlp_pool():
    names = ["L19H11", "MLP19", "MLP20", "MLP21", "MLP22", "L19H0"]
    scores = [6, 5, 1, 4, 3, 0]
    s = study.choose([{"names": names, "rel": "D:neutral", "j": scores, "qk": scores}])[
        "D:neutral"
    ]
    assert s["qk"] == ["L19H11", "MLP19", "MLP21", "MLP22"]
    assert s["qk_matched"] == ["L19H11", "MLP19"]
    assert s["qk_low"] == ["L19H0", "MLP20"]
