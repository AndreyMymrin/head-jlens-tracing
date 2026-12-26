import json
from collections import Counter
from pathlib import Path

from head_jlens_tracing.jlens import prospective as study


def test_panel():
    rows = study.panel()
    assert len(rows) == 1920
    assert set(Counter(r["rel"] for r in rows).values()) == {128}
    dev = {r["world"] for r in rows if r["split"] == "dev"}
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair"] == b["pair"]
        assert (a["world"] in dev) == (a["split"] == "dev")
        assert (a["answer"] == b["answer"]) == (a["template"] == "shared")
        for r in (a, b):
            j = r["id"] % 2
            assert f"The {r['items'][j]} is {r['answer']}." in r["question"]


def test_frozen():
    orders = json.loads(Path(study.__file__).with_name("prospective.json").read_bytes())
    for arm in ["q", "k"]:
        assert set(map(tuple, orders[arm])) == set(study.c.sites(0, 23))
    assert orders["q"][:4] == [[22, "m", 0], [19, "m", 0], [21, "m", 0], [22, "h", 11]]

