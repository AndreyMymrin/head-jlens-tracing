from head_jlens_tracing.experiments.three_hop import dataset,scene

def test_paired_three_hop_design():
    splits=dataset()
    ids=[f["id"] for fs in splits.values() for f in fs]
    assert len(set(ids))==len(ids)==104
    for fs in splits.values():
        for f in fs:
            for rule in (0,1):
                for same in (True,False):
                    for owner in (0,1):
                        segments,answer=scene(f,owner,rule,same)
                        text="".join(s for s,_ in segments)
                        locker=f["lockers"][owner]
                        item=f["items"][owner^rule]
                        assert f"Alice owns locker {locker}." in text
                        assert f"Locker {locker} contains the {item}." in text
                        assert f"The {item} is {answer}." in text
                        assert answer==f["colors"][0 if same else owner^rule]
