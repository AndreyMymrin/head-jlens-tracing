from head_jlens_tracing.jlens.citybench import dataset


def test_city_splits():
    rows = dataset()
    assert len(rows)==180
    assert len({r["labels"][0] for r in rows})==180
    for start in range(0,180,3):
        triple = rows[start:start+3]
        assert len({r["split"] for r in triple})==1
        assert len({r["questions"][1] for r in triple})==1
        for r in triple:
            assert all(r["labels"][0] in r["questions"][t] for t in (0,2))
