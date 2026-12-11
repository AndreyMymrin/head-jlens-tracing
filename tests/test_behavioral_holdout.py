import pytest
from head_jlens_tracing.experiments.behavioral_holdout import independent_families, clustered_summary
from head_jlens_tracing.experiments.three_hop import dataset, scene


def test_holdout_is_disjoint_deterministic_and_preserves_task():
    families = independent_families()
    assert families == independent_families()
    assert families != independent_families(seed=17)
    reserved = {f["id"] for split in dataset().values() for f in split}
    groups = {f["cluster"] for f in families}
    assert len(groups) == 40
    assert not groups & reserved
    assert len(families) == len({f["id"] for f in families}) == 320
    prompts = set()
    for f in families:
        assert len(set(f["colors"])) == 4
        assert sorted(f["order"]) == list(range(12))
        for owner in (0, 1):
            for rule in (0, 1):
                segments, expected = scene(f, owner, rule, False)
                text = "".join(t for t, _ in segments)
                assert text not in prompts
                prompts.add(text)
                assert expected == f["colors"][owner ^ rule]
    assert len(prompts) == 1280


def test_clustered_pair_scores_and_missing_data():
    families = independent_families(variants=1)[:2]
    records = []
    for f in families:
        for o in (0, 1):
            for r in (0, 1):
                expected = scene(f, o, r, False)[1]
                records.append(dict(family=f["id"], owner=o, rule=r,
                                    raw=expected.title()+".", expected=expected))
    records[0]["raw"] = "invalid"
    result = clustered_summary(records, families, repeats=100)
    assert result["assignment_clusters"] == 2
    assert result["individual"]["accuracy"] == 7/8
    assert result["ownership"]["accuracy"] == 3/4
    assert result["rule"]["accuracy"] == 3/4
    with pytest.raises(ValueError, match="Incomplete"):
        clustered_summary(records[:-1], families)
    with pytest.raises(ValueError, match="Duplicate"):
        clustered_summary(records+records[:1], families)


def test_variants_do_not_inflate_cluster_count():
    families = independent_families(variants=3)
    records = [dict(family=f["id"],owner=o,rule=r,expected=f["colors"][o^r],
                    raw=f["colors"][o^r]) for f in families for o in (0,1) for r in (0,1)]
    result = clustered_summary(records, families, repeats=100)
    assert result["assignment_clusters"] == 40
    assert result["scene_variants"] == 120
    assert result["ownership"]["low"] == result["ownership"]["high"] == 1
    with pytest.raises(ValueError):
        independent_families(variants=0)


def test_parent_forwards_holdout_protocol_and_continues_after_failed_gate(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from head_jlens_tracing.experiments import compare_three_hop as comparison
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({m: {} for m in comparison.MODELS}))
    root = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["compare", "run", "--manifest", str(manifest),
        "--run-dir", str(root), "--suite", "independent", "--seed", "123", "--variants", "8"])
    calls = []
    def worker(command, **kwargs):
        assert command[command.index("--suite")+1] == "independent"
        assert command[command.index("--seed")+1] == "123"
        assert command[command.index("--variants")+1] == "8"
        model = command[command.index("--model")+1]
        calls.append(model)
        folder = Path(command[command.index("--run-dir")+1])
        folder.mkdir()
        (folder/"summary.json").write_text(json.dumps(dict(passed=False)))
        return SimpleNamespace(returncode=0)
    from pathlib import Path
    monkeypatch.setattr(comparison.subprocess, "run", worker)
    comparison.main()
    assert calls == list(comparison.MODELS)
    assert json.loads((root/"status.json").read_text())["status"] == "comparison_complete"
    assert json.loads((root/"protocol.json").read_text())["suite"] == "independent"
