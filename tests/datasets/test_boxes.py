import json
from collections import defaultdict

import pytest

from head_jlens_tracing.datasets.boxes import generate, questions


def test_counterfactuals_and_splits(tmp_path):
    tmp_path = tmp_path / "dataset"
    cfg = {"seed": 7, "families_per_split": {"train": 142, "validation": 1, "test": 1}}
    generate(cfg, tmp_path)
    seen_worlds = set()
    seen_families = set()
    for split, count in cfg["families_per_split"].items():
        groups = defaultdict(dict)
        for line in (tmp_path / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            owners, colors = row["person_to_box"], row["box_to_color"]
            world = (tuple(owners.items()), tuple(colors.items()))
            assert world not in seen_worlds
            seen_worlds.add(world)
            queries = list(questions(row))
            assert len({q["prompt"] for q in queries}) == 12
            for q in queries:
                if q["kind"] == "two_hop":
                    assert q["bridge"] == owners[q["person"]]
                    assert q["answer"] == colors[q["bridge"]]
                elif q["kind"] == "person_to_box":
                    assert q["answer"] == owners[q["person"]]
                else:
                    assert q["answer"] == colors[q["box"]]
            groups[row["family_id"]][row["name_swap"], row["color_swap"]] = row
        assert len(groups) == count
        assert seen_families.isdisjoint(groups)
        seen_families.update(groups)
        for variants in groups.values():
            base = variants[False, False]
            owners, colors = base["person_to_box"], base["box_to_color"]
            a, b = owners["Alice"], owners["Bob"]
            for (n, c), row in variants.items():
                assert len(variants) == 4
                assert row["person_to_box"]["Alice"] == (b if n else a)
                assert row["box_to_color"][a] == colors[b if c else a]
    assert len(seen_worlds) == 576


def test_reuse_and_protect(tmp_path):
    tmp_path = tmp_path / "dataset"
    cfg = {"seed": 1, "families_per_split": dict(train=2, validation=1, test=1)}
    assert generate(cfg, tmp_path) == generate(cfg, tmp_path)
    (tmp_path / "test.jsonl").write_text("changed")
    with pytest.raises(FileExistsError):
        generate(cfg, tmp_path)
    assert (tmp_path / "test.jsonl").read_text() == "changed"
