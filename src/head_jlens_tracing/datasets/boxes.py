"""Generate matched two-hop retrieval scenes using only the standard library."""

import hashlib
import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

NAMES = ("Alice", "Bob", "Carol", "David")
BOXES = ("A", "B", "C", "D")
COLORS = ("blue", "green", "red", "yellow")
SPLITS = ("train", "validation", "test")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _scene(family, boxes, colors, name_swap, color_swap, seed):
    boxes, colors = list(boxes), list(colors)
    i, j = (BOXES.index(box) for box in boxes[:2])
    if name_swap:
        boxes[0], boxes[1] = boxes[1], boxes[0]
    if color_swap:
        colors[i], colors[j] = colors[j], colors[i]
    owners = dict(zip(NAMES, boxes))
    contents = dict(zip(BOXES, colors))

    # Hold fact positions fixed across the four counterfactual variants.
    order = lambda label: _digest(f"{seed}/{family}/{label}")
    facts = [f"Box {b} contains {contents[b]}." for b in sorted(BOXES, key=order)]
    facts += [f"{n} has box {owners[n]}." for n in sorted(NAMES, key=order)]
    return {
        "family_id": family,
        "scene_id": f"{family}-n{int(name_swap)}c{int(color_swap)}",
        "name_swap": name_swap,
        "color_swap": color_swap,
        "person_to_box": owners,
        "box_to_color": contents,
        "context": "Use only the facts in this scenario.\n" + "\n".join(facts),
    }


def questions(scene):
    """Yield the 12 distinct prompt/answer records for a stored scene."""
    def item(kind, question, answer, **metadata):
        return dict(kind=kind, prompt=f"{scene['context']}\nQuestion: {question}\nAnswer:",
                    answer=answer, **metadata)

    for name, box in scene["person_to_box"].items():
        yield item("person_to_box", f"Which box does {name} have?", box, person=name)
        yield item("two_hop", f"What color is in {name}'s box?", scene["box_to_color"][box],
                   person=name, bridge=box)
    for box, color in scene["box_to_color"].items():
        yield item("box_to_color", f"What color is in box {box}?", color, box=box)


def generate(config, output):
    """Publish a complete dataset, or reuse a byte-identical directory."""
    counts = config["families_per_split"]
    seed = config["seed"]
    if type(seed) is not int or set(counts) != set(SPLITS) or any(
        type(n) is not int or n < 1 for n in counts.values()
    ):
        raise ValueError("Expected an integer seed and three positive family counts")

    families = []
    for boxes in permutations(BOXES):
        if boxes[0] > boxes[1]:
            continue
        i, j = (BOXES.index(box) for box in boxes[:2])
        for colors in permutations(COLORS):
            if colors[i] < colors[j]:
                family = "boxes-" + "".join(boxes) + "-" + "-".join(colors)
                families.append((family, boxes, colors))
    if sum(counts.values()) > len(families):
        raise ValueError(f"Only {len(families)} distinct families available")
    families.sort(key=lambda f: _digest(f"{seed}/{f[0]}"))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        manifest = {"schema": "boxes-v1", "seed": seed, "splits": {}}
        offset = 0
        for split in SPLITS:
            count = counts[split]
            path = staging / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for family, boxes, colors in families[offset:offset + count]:
                    for n in (False, True):
                        for c in (False, True):
                            scene = _scene(family, boxes, colors, n, c, seed)
                            stream.write(json.dumps(scene, ensure_ascii=False) + "\n")
            manifest["splits"][split] = {
                "families": count, "scenes": count * 4,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            offset += count
        (staging / "manifest.json").write_bytes(
            (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        )
        if output.exists():
            if not all((output / p.name).is_file() and (output / p.name).read_bytes() == p.read_bytes()
                       for p in staging.iterdir()):
                raise FileExistsError(f"Different or incomplete dataset at {output}")
        else:
            staging.rename(output)
    return manifest
