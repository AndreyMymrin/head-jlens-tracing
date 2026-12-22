"""Crossed factual tasks. Keep the Citybench country split and three cities."""
from collections import defaultdict
from itertools import permutations
import logging
import re
import unicodedata

from .citybench import dataset
from .expanded import atomic_json, encode_prompt

CURRENCY = {
    "Euro": "Austria Belgium Croatia Estonia Finland Greece Ireland Latvia Lithuania Netherlands Slovakia Slovenia",
    "Swiss franc": "Switzerland", "Thai baht": "Thailand",
    "Hungarian forint": "Hungary", "Polish zloty": "Poland", "Danish krone": "Denmark",
    "Norwegian krone": "Norway", "Icelandic krona": "Iceland", "Romanian leu": "Romania",
    "Vietnamese dong": "Vietnam", "Moroccan dirham": "Morocco", "Ghanaian cedi": "Ghana",
    "Nigerian naira": "Nigeria", "Malaysian ringgit": "Malaysia", "Bangladeshi taka": "Bangladesh",
    "Peruvian sol": "Peru", "Saudi riyal": "Saudi Arabia", "New Zealand dollar": "New Zealand",
    "Argentine peso": "Argentina", "Chilean peso": "Chile", "Colombian peso": "Colombia",
    "Pakistani rupee": "Pakistan", "Nepalese rupee": "Nepal", "US dollar": "Ecuador",
    "Philippine peso": "Philippines", "Ukrainian hryvnia": "Ukraine",
    "Kenyan shilling": "Kenya", "Tanzanian shilling": "Tanzania", "Ugandan shilling": "Uganda",
    "Tunisian dinar": "Tunisia", "Algerian dinar": "Algeria", "Iraqi dinar": "Iraq",
    "Jordanian dinar": "Jordan", "Zambian kwacha": "Zambia", "Ethiopian birr": "Ethiopia",
}
REGIONS = {
    "Europe": "Austria Belgium Croatia Denmark Estonia Finland Greece Hungary Iceland Ireland Latvia Lithuania Netherlands Norway Poland Romania Serbia Slovakia Slovenia Switzerland Ukraine Bulgaria",
    "Africa": "Morocco Nigeria Kenya Tanzania Ghana Ethiopia Uganda Algeria Tunisia Senegal Zimbabwe Zambia",
    "Asia": "Thailand Vietnam Philippines Pakistan Bangladesh Nepal Malaysia Iran Iraq Jordan Lebanon Syria Afghanistan Uzbekistan",
    "North America": "Cuba Jamaica",
    "South America": "Argentina Chile Colombia Peru Ecuador Uruguay Venezuela",
}
RELATIONS = ("capital","currency","continent")
ORDERS = ("relation_first","entity_first")


def facts():
    rows = []
    for r in dataset():
        city,country,capital = r["labels"]
        answers = {"capital":capital}
        for currency,names in CURRENCY.items():
            if country==names or (currency=="Euro" and country in names.split()):
                answers["currency"] = currency
        for region,names in REGIONS.items():
            if country in names.split() or (country=="Saudi Arabia" and region=="Asia"):
                answers["continent"] = region
        if country=="New Zealand":
            answers["continent"] = "Oceania"
        rows.append(dict(city=city,country=country,split=r["split"],answers=answers))
    return rows


def norm(t):
    return "".join(c for c in unicodedata.normalize("NFD",t) if not unicodedata.combining(c)).strip().rstrip(".!").casefold()


def correct(text,answer):
    aliases = {norm(answer)}
    if answer in CURRENCY:
        aliases.add(norm(answer.split()[-1]))
        aliases.update({"Euro":{"eur"},"US dollar":{"usd","united states dollar"}}.get(answer,set()))
    return norm(text) in aliases


def prompts():
    seen = set()
    rows = []
    for fact in facts():
        for explicit in (False,True):
            entity = fact["country" if explicit else "city"]
            for rel,answer in fact["answers"].items():
                for order in ORDERS:
                    key = (entity,explicit,rel,order)
                    if key in seen:
                        continue
                    seen.add(key)
                    subject = entity if explicit else "the country containing the city of "+entity
                    if order=="relation_first":
                        question = f"What is the {rel} of {subject}?"
                    else:
                        question = f"Consider {subject}. What is its {rel}?"
                    question += " Answer with the name only."
                    rows.append(dict(**fact,entity=entity,explicit=explicit,rel=rel,order=order,
                                     answer=answer,question=question,id=len(rows)))
    return rows


def tokenize(tok,style,r):
    rendered,x = encode_prompt(tok,r["question"],style)
    enc = tok(rendered,add_special_tokens=style=="completion",return_offsets_mapping=True)
    if enc.input_ids!=x.input_ids[0].tolist():
        raise ValueError("Offset mismatch")
    start = rendered.index(r["question"])
    end = start+len(r["question"])
    def span(word):
        a = rendered.index(word,start,end)
        return [i for i,(l,h) in enumerate(enc.offset_mapping) if h>a and l<a+len(word)]
    ent,rel = span(r["entity"]),span(r["rel"])
    suffix = [i for i,(l,h) in enumerate(enc.offset_mapping) if l>=end]
    punct = [i for i,(l,h) in enumerate(enc.offset_mapping) if start<=l<end and
             re.fullmatch(r"[?.!,]+",rendered[l:h].strip())]
    rest = [i for i,(l,h) in enumerate(enc.offset_mapping) if max(ent+rel)<i and l<end and i not in punct]
    used = set(ent+rel+suffix+punct+rest)
    r.update(ids=enc.input_ids,groups=dict(entity=ent,relation=rel,question_suffix=rest,
             punctuation=punct,chat_suffix=suffix,other=sorted(set(range(len(enc.input_ids)))-used),
             final=[len(enc.input_ids)-1]))
    if not ent or not rel:
        raise ValueError("Missing semantic span")
    return x.input_ids


def gate(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["split"],r["rel"],r["order"],r["explicit"]].append(r)
    result = {}
    for key,rs in buckets.items():
        stats = {}
        for tag in ("changed","same","within"):
            pairs = [(a,b) for a,b in permutations(rs,2) if
                     ("within" if a["country"]==b["country"] else
                      "same" if a["answer"]==b["answer"] else "changed")==tag]
            passed = sum(a["ok"] and b["ok"] for a,b in pairs)
            stats[tag] = dict(total=len(pairs),passed=passed,eligible=bool(pairs) and passed>=.8*len(pairs))
        result[key] = stats
    return result


def select(rows,stats):
    valid = [r for r in rows if r["ok"] and stats[r["split"],r["rel"],r["order"],r["explicit"]]["changed"]["eligible"]]
    jobs = []
    for a in valid:
        if a["explicit"]:
            continue
        rel = a["rel"]
        pool = [b for b in valid if b["split"]==a["split"] and b["order"]==a["order"] and b!=a]
        strata = stats[a["split"],rel,a["order"],False]
        for tag in ("within","same","changed","relation","cross","explicit"):
            if tag in ("within","same") and not strata[tag]["eligible"]:
                continue
            candidates = []
            for b in pool:
                if b["explicit"]!=(tag=="explicit"):
                    continue
                same = a["country"]==b["country"]
                if (b["rel"]==rel)!=(tag in ("within","same","changed")):
                    continue
                if same!=(tag in ("within","relation")):
                    continue
                if tag=="relation" and b["city"]!=a["city"]:
                    continue
                target = b["answers"].get(rel)
                if not target or (target==a["answer"])!=(tag in ("within","same","relation")):
                    continue
                if tag in ("cross","explicit"):
                    if len({a["answer"],target,b["answer"]})!=3:
                        continue
                    if not any(c["country"]==b["country"] and c["rel"]==rel and
                               c["explicit"]==b["explicit"] and c["entity"]==b["entity"] for c in pool):
                        continue
                candidates.append(b)
            if candidates:
                candidates.sort(key=lambda b:(abs(len(b["groups"]["entity"])-len(a["groups"]["entity"])),
                                               (b["id"]-a["id"])%len(rows)))
                b = candidates[0]
                jobs.append(dict(source=a["id"],donor=b["id"],split=a["split"],tag=tag,
                                 target=b["answers"][rel],order=a["order"],rel=rel,country=a["country"]))
    return jobs


def prepare(s,root):
    rows = prompts()
    for i,r in enumerate(rows):
        x = tokenize(s.tok,s.style,r)
        r["raw"] = s.answer(x.cuda())
        r["ok"] = correct(r["raw"],r["answer"])
        if i%20==0 or i+1==len(rows):
            logging.info("Behavior %d/%d",i+1,len(rows))
    stats = gate(rows)
    jobs = select(rows,stats)
    atomic_json(root/"gate.json",dict(rows=rows,stats=[dict(key=k,**v) for k,v in stats.items()],jobs=jobs))
    if not all(any(j["tag"]=="changed" and j["rel"]=="capital" and j["split"]==part
                   for j in jobs) for part in ("dev","test")):
        raise ValueError("Capital gate failed. Inspect gate.json")
    return rows,jobs
