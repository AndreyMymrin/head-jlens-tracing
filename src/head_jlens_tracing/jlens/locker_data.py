"""Locked paired panel for L19H11 and the independent L23 MLP replication."""

import random

from . import chain_data

NAMES = [
    "Sam",
    "Tom",
    "Ben",
    "Max",
    "Jack",
    "Rose",
    "Jane",
    "Ann",
    "Paul",
    "John",
    "James",
    "Mary",
]
OBJECTS = ["coin", "ring", "key", "book", "ball", "cup", "pen", "hat", "star", "bell"]
COLORS = ["red", "blue", "green", "yellow", "white", "black", "pink", "brown"]
LETTERS = list("KLMNPQRST")
FIELDS = ("name", "letter", "object", "answer")
GEO = ("capital", "continent", "iso2")
# Adjacent rows have different answers for all three relations.
FACTS = """Dortmund|Germany|Berlin|Europe|DE
Osaka|Japan|Tokyo|Asia|JP
Toulouse|France|Paris|Europe|FR
Sydney|Australia|Canberra|Oceania|AU
Verona|Italy|Rome|Europe|IT
Toronto|Canada|Ottawa|North America|CA
Bilbao|Spain|Madrid|Europe|ES
Salvador|Brazil|Brasilia|South America|BR
Liverpool|United Kingdom|London|Europe|GB
Busan|South Korea|Seoul|Asia|KR
Trondheim|Norway|Oslo|Europe|NO
Chennai|India|New Delhi|Asia|IN
Gothenburg|Sweden|Stockholm|Europe|SE
Auckland|New Zealand|Wellington|Oceania|NZ
Rotterdam|Netherlands|Amsterdam|Europe|NL
Giza|Egypt|Cairo|Africa|EG
Porto|Portugal|Lisbon|Europe|PT
Shanghai|China|Beijing|Asia|CN
Salzburg|Austria|Vienna|Europe|AT
Mombasa|Kenya|Nairobi|Africa|KE
Odense|Denmark|Copenhagen|Europe|DK
Guadalajara|Mexico|Mexico City|North America|MX
Cork|Ireland|Dublin|Europe|IE
Rosario|Argentina|Buenos Aires|South America|AR
Gdynia|Poland|Warsaw|Europe|PL
Phuket|Thailand|Bangkok|Asia|TH
Tampere|Finland|Helsinki|Europe|FI
Lahore|Pakistan|Islamabad|Asia|PK
Ghent|Belgium|Brussels|Europe|BE
Casablanca|Morocco|Rabat|Africa|MA
Patras|Greece|Athens|Europe|GR
Medellin|Colombia|Bogota|South America|CO"""


def scene(rng, n, kind, template):
    names, letters, objects, colors = [
        rng.sample(pool, n) for pool in (NAMES, LETTERS, OBJECTS, COLORS)
    ]
    assignments = letters.copy()
    contents = objects.copy()
    if kind == "A":
        assignments[1] = assignments[0]
    if kind == "B":
        contents[1] = contents[0]
    if kind == "C":
        colors[1] = colors[0]
    order = list(range(3 * n))
    rng.shuffle(order)
    result = []
    for side in [0, 1]:
        who = 0 if kind == "E" else side
        palette = colors.copy()
        if side and kind == "E":
            palette[0], palette[1] = palette[1], palette[0]
        facts = [f"{a} has locker {b}." for a, b in zip(names, assignments)]
        facts.extend(f"Locker {a} contains a {b}." for a, b in zip(letters, contents))
        facts.extend(f"The {a} is {b}." for a, b in zip(objects, palette))
        name = names[who]
        letter = assignments[who]
        obj = contents[letters.index(letter)]
        answer = palette[objects.index(obj)]
        query = [
            f"What color is the object in {name}'s locker?",
            f"Give the color of the item in the locker assigned to {name}.",
            f"Which color is the item stored in {name}'s locker?",
            f"For {name}, what color is the object in the assigned locker?",
        ][template]
        q = (
            " ".join(facts[i] for i in order)
            + " "
            + query
            + " Reply with the color only."
        )
        result.append(
            {
                "name": name,
                "letter": letter,
                "object": obj,
                "answer": answer,
                "question": q,
                "n": n,
                "kind": kind,
                "foil": next(c for c in palette if c != answer),
            }
        )
    return result


def panel():
    rng = random.Random(251219)
    rows = []

    def add(rel, split, i, pair):
        for row in pair:
            rows.append(
                dict(
                    row,
                    id=len(rows),
                    pair=len(rows) // 2,
                    template=i,
                    rel=rel,
                    split=split,
                    aliases=[row["answer"]],
                )
            )

    for n in (3, 4, 5):
        for split, count in [("dev", 12), ("test", 80)]:
            for i in range(count):
                add(f"size{n}", split, i % 4, scene(rng, n, "D", i % 4))
    for kind in "ABCE":
        for i in range(32):
            add(kind, "test", i % 4, scene(rng, 4, kind, i % 4))
    for col, rel in enumerate(GEO, 2):
        label = {
            "capital": "capital city",
            "continent": "continent",
            "iso2": "two-letter ISO 3166-1 alpha-2 country code",
        }[rel]
        pair = []
        for i, line in enumerate(FACTS.splitlines()):
            v = line.split("|")
            template = i // 2 % 2
            q = (
                f"In which country is {v[0]} located? Return only that country's {label}."
                if template
                else f"Find the country where {v[0]} is located. Give its {label} only."
            )
            pair.append(
                {"city": v[0], "country": v[1], "answer": v[col], "question": q}
            )
            if i % 2:
                add(rel, "test", template, pair)
                pair = []
    return rows


def annotate(s, row):
    text, _ = chain_data.encode_prompt(s.tok, row["question"], s.style)
    enc = s.tok(
        text, add_special_tokens=s.style == "completion", return_offsets_mapping=True
    )
    if enc.input_ids != row["ids"]:
        raise ValueError("Tokenizer mismatch")
    end = text.index(row["question"]) + len(row["question"])
    row["chat"] = [
        i
        for i, (l, h) in enumerate(enc.offset_mapping)
        if l >= end and i < len(row["ids"]) - 1
    ]
    if not row["chat"]:
        raise ValueError("Missing chat suffix")


def schedule(rows, jobs):
    rng = random.Random(1911)
    plan = {"dev": [], "test": [], "geo": []}
    passed = {j["rel"] for j in jobs}
    groups = {}
    for a, b in zip(rows[::2], rows[1::2]):
        rel = a["rel"]
        if rel not in passed or not (a["ok"] and b["ok"]):
            continue
        item = {
            "pair": a["pair"],
            "rel": rel,
            "template": a["template"],
            "source": a["id"],
            "donor": b["id"],
        }
        if rel in GEO:
            plan["geo"].append(item)
        elif a["split"] == "dev":
            plan["dev"].append(item)
        else:
            groups.setdefault(rel, []).append(item)
    for rel, items in groups.items():
        equal = [
            j
            for j in items
            if len(rows[j["source"]]["ids"]) == len(rows[j["donor"]]["ids"])
            and rows[j["source"]]["chat"] == rows[j["donor"]]["chat"]
        ]
        deep = rng.sample(equal, min(len(equal), 8)) if rel.startswith("size") else []
        for j in items:
            for src, dst in [(j["source"], j["donor"]), (j["donor"], j["source"])]:
                plan["test"].append(dict(j, source=src, donor=dst, deep=j in deep))
    return plan
