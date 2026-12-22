"""Frozen disjoint geography panel. Concept and answer labels are never model-generated."""
from itertools import permutations
import logging
from .crossed_data import correct, tokenize
from .fit_9b import atomic_json

FACTS = """Brazil|Sao Paulo|Brasilia|South America
Mexico|Guadalajara|Mexico City|North America
Canada|Toronto|Ottawa|North America
Australia|Sydney|Canberra|Oceania
China|Shanghai|Beijing|Asia
Japan|Osaka|Tokyo|Asia
South Korea|Busan|Seoul|Asia
India|Mumbai|New Delhi|Asia
Egypt|Alexandria|Cairo|Africa
Portugal|Porto|Lisbon|Europe
Italy|Milan|Rome|Europe
Spain|Barcelona|Madrid|Europe
Germany|Munich|Berlin|Europe
France|Marseille|Paris|Europe
Sweden|Gothenburg|Stockholm|Europe
Turkey|Istanbul|Ankara|Asia
Russia|Novosibirsk|Moscow|Europe
United States|Chicago|Washington|North America
United Kingdom|Manchester|London|Europe
Paraguay|Ciudad del Este|Asuncion|South America
Belarus|Gomel|Minsk|Europe
Angola|Benguela|Luanda|Africa
Cameroon|Douala|Yaounde|Africa
Cambodia|Siem Reap|Phnom Penh|Asia"""


def fresh(old):
    seen={r["country"] for r in old}
    cities={r["city"] for r in old}
    rows=[]
    for line in FACTS.splitlines():
        country,city,capital,continent=line.split("|")
        if country in seen or city in cities:
            raise ValueError("Overlapping panel")
        seen.add(country)
        cities.add(city)
        for rel,answer in [("capital",capital),("continent",continent)]:
            if rel=="continent" and country in ("Russia","Turkey"):
                continue
            question=f"What is the {rel} of the country in which {city} is located? Reply with the name only."
            rows.append(dict(city=city,entity=city,country=country,rel=rel,answer=answer,
                             question=question,id=len(rows),split="independent"))
    return rows


def gate(rows):
    jobs=[]
    stats={}
    for rel in ("capital","continent"):
        rs=[r for r in rows if r["rel"]==rel]
        pairs=[(a,b) for a,b in permutations(rs,2) if a["answer"]!=b["answer"]]
        n=sum(a["ok"] and b["ok"] for a,b in pairs)
        passed=bool(pairs) and 5*n>=4*len(pairs)
        stats[rel]=dict(total=len(pairs),correct=n,passed=passed)
        if passed:
            for i,a in enumerate(rs):
                for b in rs[i+1:]+rs[:i]:
                    if a["ok"] and b["ok"] and a["answer"]!=b["answer"]:
                        jobs.append(dict(source=a["id"],donor=b["id"],target=b["answer"],
                                         country=a["country"],rel=rel,split="independent"))
                        break
    return stats,jobs


def prepare(s,old,root):
    rows=fresh(old)
    for r in rows:
        r["raw"]=s.answer(tokenize(s.tok,s.style,r).cuda())
        r["ok"]=correct(r["raw"],r["answer"])
        if r["answer"]=="Washington" and r["raw"].strip().lower().rstrip(".") in (
                "washington, d.c","washington dc","washington, dc","washington d.c"):
            r["ok"]=True
    stats,jobs=gate(rows)
    atomic_json(root/"independent.json",dict(rows=rows,stats=stats,jobs=jobs))
    logging.info("Independent gate %s",stats)
    return rows,jobs
