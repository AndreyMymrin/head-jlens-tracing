from head_jlens_tracing.jlens import review_transfer as rt


def test_paired():
    rows = rt.panel()
    assert len(rows) == 800
    for a, b, x, y in zip(*[rows[i::4] for i in range(4)]):
        for real, fake in [(a, x), (b, y)]:
            assert real["answer"] == fake["answer"]
            assert real["query"] == fake["query"]
            assert fake["question"].count(fake["object"]) == 2
            assert fake["object"] in rt.FICTION
        assert x["answer"] != y["answer"]


def test_selection():
    assert len(rt.SITES) == 99
    groups = rt.select([{rt.sr.c.name(t): i for i, t in enumerate(rt.SITES)}])
    for n in [1, 4, 8, 16]:
        for j in range(3):
            top, control = groups[f"top{n}"], groups[f"control{n}_{j}"]
            assert not set(top) & set(control)
            assert len(set(control)) == n
            assert [t[0] for t in top] == [t[0] for t in control]
