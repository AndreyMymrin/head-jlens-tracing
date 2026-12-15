import json
from collections import Counter
import pytest
from head_jlens_tracing.experiments import expanded as e


def test_new_assignment_orbits_and_balance():
    data=e.dataset()
    assert data==e.dataset()
    seen=set()
    for split,fs in data.items():
        count=2 if split=="selection" else 1
        assert len(fs)==225*count
        assert set(Counter(f["stratum"] for f in fs).values())=={count}
        for f in fs:
            assert set(f["lockers"])-set(e.BOXES) or set(f["items"])-set(e.ITEMS)
            assert len(set(f["colors"]))==4
            for o in range(2):
                for r in range(2):
                    parts,expected=e.scene(f,o,r,False)
                    facts=frozenset(parts[0][0].splitlines()[1:13])
                    assert len(facts)==12 and facts not in seen
                    seen.add(facts)
                    locker=f["lockers"][o]
                    item=f["items"][o^r]
                    assert f"Alice owns locker {locker}." in facts
                    assert f"Locker {locker} contains the {item}." in facts
                    assert f"The {item} is {expected}." in facts
    assert len(seen)==4500


def records(fs):
    return [dict(family=f["id"],owner=o,rule=r,expected=f["colors"][o^r],raw=f["colors"][o^r])
            for f in fs for o in range(2) for r in range(2)]


def test_gate_boundary_and_evidence(tmp_path):
    data=e.dataset()
    fs=data["validation"]
    rows=records(fs)
    for row in rows[:180]:
        row["raw"]="invalid"
    result=e.score(rows,fs)
    assert result["passed"] and result["ownership_correct"]==result["rule_correct"]==360
    def save(name,value):
        (tmp_path/name).write_text(json.dumps(value))
    save("protocol.json",dict(revision=e.REVISION,profile=e.PROFILE,thinking=False,dataset=e.fingerprint(data)))
    save("status.json",dict(status="gate_failed"))
    with pytest.raises(ValueError):
        e.approved_split(tmp_path)
    save("status.json",dict(status="gate_passed",records=e.fingerprint(rows)))
    save("gate.json",result)
    path=tmp_path/"generations.jsonl"
    path.write_text("\n".join(map(json.dumps,rows)))
    assert e.approved_split(tmp_path)==data["selection"]
    rows[180]["raw"]="invalid"
    assert not e.score(rows,fs)["passed"]
    path.write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError):
        e.approved_split(tmp_path)
    with pytest.raises(ValueError):
        e.score(rows[:-1],fs)
    with pytest.raises(ValueError):
        e.score(rows+rows[:1],fs)
