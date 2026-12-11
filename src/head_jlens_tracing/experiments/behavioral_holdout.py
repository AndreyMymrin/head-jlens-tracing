"""Independent three-hop scenes and assignment-cluster uncertainty."""
import itertools
import random
from collections import defaultdict

from .three_hop import dataset, ITEMS
from .pipeline import parse
from ..datasets.boxes import BOXES, COLORS


def independent_families(seed=20261211, variants=8):
    if variants < 1:
        raise ValueError("variants must be positive")
    reserved = {f["id"] for split in dataset().values() for f in split}
    rng = random.Random(seed)
    families = []
    for lockers in itertools.permutations(BOXES):
        if lockers[0] > lockers[1]:
            continue
        for items in itertools.permutations(ITEMS):
            if items[0] > items[1]:
                continue
            group = "".join(lockers) + "-" + "-".join(items)
            if group in reserved:
                continue
            seen = set()
            for variant in range(variants):
                while True:
                    colors = rng.sample(list(COLORS), 4)
                    order = rng.sample(range(12), 12)
                    signature = (tuple(colors), tuple(order))
                    if signature not in seen:
                        seen.add(signature)
                        break
                families.append(dict(id=f"{group}-v{variant:03d}", cluster=group,
                                     lockers=list(lockers), items=list(items),
                                     colors=colors, order=order))
    rng.shuffle(families)
    return families


def clustered_summary(records, families, repeats=2000):
    expected_ids = {f["id"] for f in families}
    observations = {}
    for row in records:
        key = (row["family"], row["owner"], row["rule"])
        if key in observations:
            raise ValueError("Duplicate generation")
        observations[key] = parse(row["raw"], COLORS) == row["expected"]
    expected_keys = {(fid, o, r) for fid in expected_ids for o in (0, 1) for r in (0, 1)}
    if set(observations) != expected_keys:
        raise ValueError("Incomplete or unexpected generations")
    groups = defaultdict(list)
    for f in families:
        ok = lambda o, r: observations[f["id"], o, r]
        groups[f.get("cluster", f["id"])].append((
            sum(ok(o, r) for o in (0, 1) for r in (0, 1))/4,
            sum(ok(0, r) and ok(1, r) for r in (0, 1))/2,
            sum(ok(o, 0) and ok(o, 1) for o in (0, 1))/2,
        ))
    values = list(groups.values())
    def average(selected, metric):
        return sum(row[metric] for group in selected for row in group)/sum(map(len, selected))
    rng = random.Random(42)
    samples = [rng.choices(values, k=len(values)) for _ in range(repeats)]
    result = dict(assignment_clusters=len(values), scene_variants=len(families),
                  bootstrap_repeats=repeats, bootstrap_seed=42,
                  interval_method="percentile bootstrap of whole assignment clusters")
    for metric, name in enumerate(("individual", "ownership", "rule")):
        boot = sorted(average(sample, metric) for sample in samples)
        result[name] = dict(accuracy=average(values, metric),
                            low=boot[int(.025*repeats)], high=boot[int(.975*repeats)-1])
    return result
