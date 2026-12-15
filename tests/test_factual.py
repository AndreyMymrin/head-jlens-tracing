from head_jlens_tracing.jlens.factual import design, TOP, FOUR, hit


def test_masks():
    sites = [(l,h) for l in range(32) for h in range(16 if l%4==3 else 32)]
    d = design(sites)
    assert set(FOUR)<set(TOP)<=set(sites)
    for scope,total in (("global",880),("band",400)):
        prev = set()
        for pct in (1,5,10,20,30,50,75,90,100):
            x = set(d[f"{scope}_plain_0_{pct}"]["zero"])
            assert x==set(d[f"{scope}_swap_0_{pct}"]["zero"])
            assert prev < x and not x.intersection(TOP)
            assert len(x)==round(total*pct/100)
            prev = x


def test_aliases():
    assert hit("Japanese yen.","Yen")
    assert not hit("Yen and euro","Yen")
