"""Preassigned changed-answer pairs for transport experiments."""
from itertools import permutations
import logging
import random

from .crossed_data import norm
from .expanded import encode_prompt
from .fit_9b import atomic_json

GEO="""Dresden|Germany|Berlin|EUR|German
Lyon|France|Paris|EUR|French
Kyoto|Japan|Tokyo|JPY|Japanese
Seville|Spain|Madrid|EUR|Spanish
Florence|Italy|Rome|EUR|Italian
Recife|Brazil|Brasilia|BRL|Portuguese
Tromso|Norway|Oslo|NOK|Norwegian
Glasgow|United Kingdom|London|GBP|English
Brisbane|Australia|Canberra|AUD|English
Monterrey|Mexico|Mexico City|MXN|Spanish
Malmo|Sweden|Stockholm|SEK|Swedish
Guangzhou|China|Beijing|CNY|Mandarin
Incheon|South Korea|Seoul|KRW|Korean
Giza|Egypt|Cairo|EGP|Arabic
Braga|Portugal|Lisbon|EUR|Portuguese
Da Lat|Vietnam|Hanoi|VND|Vietnamese"""

LEGS="""spins a sticky web to catch flies|spider|8
makes honey in a hive|bee|6
has a long trunk and tusks|elephant|4
is a flightless bird native to Antarctica|penguin|2
has wings covered with colorful scales and emerges from a chrysalis|butterfly|6
has pincers and a curved stinging tail and is an arachnid|scorpion|8
has a long neck and a spotted coat and eats acacia leaves|giraffe|4
is the largest living bird and runs across African plains|ostrich|2
builds dams with logs using its large incisors|beaver|4
is a red beetle with black spots|ladybug|6
is a furry domestic animal that purrs and meows|cat|4
is a nocturnal bird that hoots|owl|2
is a jumping insect that chirps by rubbing its wings together|cricket|6
is a striped horse-like animal from Africa|zebra|4
is a farm bird that lays eggs and clucks|chicken|2
is a marsupial that eats eucalyptus leaves|koala|4"""

CLASSES="""dolphin mammal warm
crocodile reptile cold
frog amphibian cold
eagle bird warm
bat mammal warm
lizard reptile cold
salamander amphibian cold
sparrow bird warm
turtle reptile cold
whale mammal warm
ostrich bird warm
toad amphibian cold
snake reptile cold
penguin bird warm
elephant mammal warm
newt amphibian cold"""


def dataset():
    rows=[]
    def add(family,concept,answer,question):
        i=len(rows)
        rows.append(dict(id=i,rel=family,country=concept,answer=answer,question=question,
                         split="dev" if i%16<8 else "test"))
    for rel,k in [("capital",2),("currency",3),("language",4)]:
        label={"capital":"capital city","currency":"three-letter ISO currency code",
               "language":"most widely spoken language"}[rel]
        for line in GEO.splitlines():
            parts=line.split("|")
            add(rel,parts[1],parts[k],f"What is the {label} of the country containing the city of {parts[0]}? Reply with the answer only.")
    for line in LEGS.splitlines():
        clue,animal,n=line.split("|")
        add("legs",animal,n,f"How many legs does the adult animal that {clue} normally have? Reply with a single digit.")
    for line in CLASSES.splitlines():
        animal,cls,ans=line.split()
        add("class",cls,ans,f"Is the class of vertebrates that includes the {animal} warm-blooded or cold-blooded? Reply with just warm or cold.")
    rng=random.Random(2314)
    for _ in range(8):
        groups=[rng.sample(v,4) for v in [list("KLMN"),"coin book key ring".split(),"red blue green yellow".split()]]
        names=["Alice","Bob","Carol","David"]
        letters,objects,colors=groups
        facts=[]
        for i in range(4):
            facts.extend([f"{names[i]} has locker {letters[i]}.",f"Locker {letters[i]} contains a {objects[i]}.",
                          f"The {objects[i]} is {colors[i]}."])
        rng.shuffle(facts)
        for i in range(2):
            add("locker",objects[i],colors[i]," ".join(facts)+f" What color is the object in {names[i]}'s locker? Reply with the color only.")
    return rows


def pairs(rows):
    for i in range(0,len(rows),16):
        for j in (i,i+8):
            panel=rows[j:j+8]
            if panel[0]["rel"]=="locker":
                yield from zip(panel[::2],panel[1::2])
            else:
                order=next(p for p in permutations(panel[4:]) if all(
                    a["answer"][0]!=b["answer"][0] for a,b in zip(panel[:4],p)))
                yield from zip(panel[:4],order)


def gate(rows):
    stats={}
    jobs=[]
    for a,b in pairs(rows):
        if a["answer"]==b["answer"] or a["country"]==b["country"]:
            raise ValueError("Invalid contrast")
        stat=stats.setdefault(a["rel"],dict(total=0,correct=0))
        stat["total"]+=1
        if a["ok"] and b["ok"]:
            stat["correct"]+=1
            for u,v in [(a,b),(b,a)]:
                jobs.append(dict(source=u["id"],donor=v["id"],rel=u["rel"],country=u["country"],
                                 split=u["split"],target=v["answer"]))
    for st in stats.values():
        st["passed"]=5*st["correct"]>=4*st["total"]
    return stats,[j for j in jobs if stats[j["rel"]]["passed"]]


def prepare(s,root):
    rows=dataset()
    for r in rows:
        _,x=encode_prompt(s.tok,r["question"],s.style)
        r["ids"]=x.input_ids[0].tolist()
        r["raw"]=s.answer(x.input_ids.cuda())
        r["ok"]=norm(r["raw"])==norm(r["answer"]) or (
            r["answer"]=="Mandarin" and norm(r["raw"]) in ("chinese","mandarin chinese"))
        if (r["id"]+1)%16==0:
            logging.info("Behavior %s done",r["rel"])
    stats,jobs=gate(rows)
    atomic_json(root/"behavior.json",dict(stats=stats,rows=rows,jobs=jobs))
    logging.info("Behavioral gate %s",stats)
    return rows,jobs
