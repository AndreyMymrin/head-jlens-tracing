"""CPU tests with real scheduling, edits, hooks, report and archive."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from test_trace_study import Toy

from head_jlens_tracing.jlens import role_study as t


def test_worlds_and_gates():
    rows = t.data.panel()
    assert len(rows) == 3200
    lookup = {(r["rel"], r["world"], r["side"]): r for r in rows}
    words = sorted({v[k] for v in rows for k in t.data.base.FIELDS})
    for a, b in zip(rows[::2], rows[1::2]):
        a["ok"] = b["ok"] = a["rel"] not in ("back", "R")
        if a["rel"] in t.data.ROLES:
            changed = [k for k in t.data.base.FIELDS if a[k] != b[k]]
            assert changed == [{"G": "letter", "F": "object", "E": "answer"}[a["rel"]]]
            refs = t.data.references(lookup, a, b, words)
            assert refs == t.data.references(
                lookup, lookup["D", a["world"], 0], lookup["D", a["world"], 1], words
            )
            assert all(i != j for i, j in zip(refs[::2], refs[1::2]))
        if a["rel"].endswith("front"):
            other = lookup[a["rel"].replace("front", "back"), a["world"], 0]
            assert sorted(a["question"].split()) == sorted(other["question"].split())
            assert a["question"].rindex(a["name"]) > other["question"].rindex(a["name"])
    plan = t.data.schedule(rows)
    w = plan["worlds"]
    assert len(w["d"]) == len(w["long"]) == len(w["roles"]) == 32
    assert w["short"] == w["remap"] == []
    assert not set(w["dev_roles"]) & set(w["roles"])
    assert not set(w["dev_d"]) & set(w["d"])


def test_space_geometry():
    torch.manual_seed(1)
    key = (23, "h")
    rec = {key: torch.randn(4, 13, 16, 8)}
    natural = {key: torch.randn(2, 13, 16, 8)}
    axes = {key: torch.randn(3, 4, 16, 8)}
    grads = {key: torch.randn(1, 13, 128)}
    vs = t.spaces.vectors(
        rec,
        natural,
        axes,
        grads,
        {"empirical": torch.randn(3, 4, 8)},
        torch.randn(3, 6, 8),
        73,
    )
    clean, d, parts = vs
    assert clean.shape == d.shape == (13, 3, 8)
    for k, rest in [("object", "complement"), ("empirical", "empirical_rest")]:
        assert torch.allclose(d, parts[k] + parts[rest], atol=1e-6)
        assert torch.allclose(
            parts[k].norm(dim=-1), parts[k + "_noise"].norm(dim=-1), atol=1e-6
        )
    assert torch.allclose(parts["noise_scaled"].norm(dim=-1), d.norm(dim=-1))
    alt = torch.ones_like(clean)
    cases = list(t.spaces.probes(vs, None, alt))
    assert torch.allclose(cases[0][1][0][2], alt[:, 0] + d[:, 0])


def test_role_smoke(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_5.modeling_qwen3_5",
        NS(apply_rotary_pos_emb=lambda q, k: (q, k)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Toy()
    s = NS(
        model=model,
        tok=NS(
            encode=lambda w, **kw: [ord(w[0]) % 32],
            batch_decode=lambda y, **kw: ["Red"] * len(y),
            eos_token_id=0,
        ),
    )
    rows = t.data.panel(1, 1)
    for r in rows:
        r.update(
            ok=True,
            ids=[1, 2, 3 + r["side"], 4, 5],
            pos=4,
            chat=[3, 4],
            offsets=[-2],
            groups={
                "asked": [2],
                "early": [1],
                "query": [4],
                "all": list(range(5)),
                "other": [3],
            },
            facts=[{"object": i, "span": [i]} for i in (1, 2)],
        )
    calls = []

    def fit(model, s, prompts, widths, words):
        calls.append(1)
        return {
            k: torch.randn(3, len(words), n, 32 // n)
            for k in t.g.r.KEYS
            for n in [1 if k[1] == "m" else 16 if k[0] % 4 == 3 else 32]
        }

    monkeypatch.setattr(t.data, "panel", lambda: rows)
    monkeypatch.setattr(t.data, "prepare", lambda *a: None)
    monkeypatch.setattr(t.chain_data, "prepare", lambda *a: (rows, None))
    monkeypatch.setattr(t.transfer_map, "fit", fit)
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)

        def status(stage, **values):
            t.m.atomic_json(tmp_path / "status.json", dict(status=stage, **values))

        t.run(model, s, None, None, None, tmp_path, status)
        assert calls == [1]
        status("role_study_complete")
        report = runpy.run_path(
            str(Path(__file__).parents[1] / "scripts/runpod/report_role_study.py")
        )["report"]
        report(tmp_path)
        import json
        import pytest

        jobs = json.loads((tmp_path / "plan.json").read_bytes())["jobs"]
        ntest = sum(not j["stage"].startswith("dev") for j in jobs)
        status("tested", done=ntest, total=ntest)
        (tmp_path / "commit.txt").write_text("mock")
        log = tmp_path / "progress.log"
        log.write_text(f"Role test {ntest}/{ntest} done")
        with pytest.raises(ValueError, match="Run incomplete"):
            report(tmp_path)
        log.write_text(f"Role test {ntest}/{ntest} done\nend role_study_complete\n")
        report(tmp_path)
        assert (tmp_path / "recovery.json").exists()
        assert json.loads((tmp_path / "status.json").read_bytes())["status"] == "tested"
        assert (tmp_path / "identification.csv").stat().st_size > 100
        assert (tmp_path / "roles.csv").stat().st_size > 100
        assert not any(
            m._forward_hooks or m._forward_pre_hooks for m in model.modules()
        )
    finally:
        torch.set_num_threads(n)


def test_sites_and_actual_edits():
    from head_jlens_tracing.jlens import trace_edits

    assert trace_edits.TRIPLE == [(23, "h", 0), (23, "h", 9), (23, "h", 6)]
    assert trace_edits.MATCH == [(23, "h", 2), (23, "h", 3), (23, "h", 7)]
    assert t.edits.LEGACY == [(23, "h", 0), (23, "h", 6), (27, "h", 1)]
    data = {k: torch.randn(4, 5, 32, 2) for k in t.prev.KEYS}
    masks = {
        label: [k for k, _, _ in edits]
        for label, edits, _ in t.edits.replicate(data, [0, 1])
    }
    assert masks["l23_7_reset"] == trace_edits.TRIPLE
    assert masks["legacy_7_reset"] == t.edits.LEGACY
    assert masks["old_control_7_reset"] == [(23, "h", 2), (23, "h", 7), (27, "h", 4)]
    groups = {
        label: [k for k, _, _ in edits]
        for label, edits, _ in t.edits.boundary(data, data)
    }
    assert len(set(groups["all_frozen_replay"])) == 8
    assert set(groups["all_frozen_replay"]) ^ set(groups["legacy_all_replay"]) == {
        (23, "h", 9),
        (27, "h", 1),
    }
    for l in [23, 27, 29]:
        frozen = groups[f"l{l}_frozen_replay"]
        control = groups[f"l{l}_matched_replay"]
        assert max(x[0] for x in frozen) == l
        assert not set(frozen) & set(control)
        assert [x[0] for x in frozen] == [x[0] for x in control]


def test_direct_field_decoding_has_no_zero_label_shortcut():
    from head_jlens_tracing.jlens import role_scores

    x = torch.zeros(2, 16, 12)
    dev = []
    for j, rel in enumerate(t.data.ROLES):
        z = x.clone()
        z[:, :, j] = 1.0
        dev.append((rel, z))
    models = role_scores.compare(dev, role_scores.freeze([x]))
    assert models["last/frozen/pooled/all"]["heads"] == [0, 9, 6]
    for rel, z in dev:
        assert role_scores.predict(z, models)["last/frozen/pooled/all"] == rel
