"""Frozen source-disjoint pairs for the chain validation pilot."""
from collections import defaultdict
import logging
import random

import torch

from .crossed_data import norm
from .expanded import encode_prompt
from .fit_9b import atomic_json

# City, country, capital, ISO 4217, accepted languages, continent.
GEO="""Hamburg|Germany|Berlin|EUR|German|Europe
Nice|France|Paris|EUR|French|Europe
Yokohama|Japan|Tokyo|JPY|Japanese|Asia
Valencia|Spain|Madrid|EUR|Spanish|Europe
Naples|Italy|Rome|EUR|Italian|Europe
Manaus|Brazil|Brasilia|BRL|Portuguese|South America
Tromso|Norway|Oslo|NOK|Norwegian|Europe
Leeds|United Kingdom|London|GBP|English|Europe
Melbourne|Australia|Canberra|AUD|English|Oceania
Cancun|Mexico|Mexico City|MXN|Spanish|North America
Uppsala|Sweden|Stockholm|SEK|Swedish|Europe
Shenzhen|China|Beijing|CNY|Mandarin/Chinese/Mandarin Chinese|Asia
Daegu|South Korea|Seoul|KRW|Korean|Asia
Luxor|Egypt|Cairo|EGP|Arabic|Africa
Coimbra|Portugal|Lisbon|EUR|Portuguese|Europe
Hoi An|Vietnam|Hanoi|VND|Vietnamese|Asia
Boston|United States|Washington|USD|English|North America
Vancouver|Canada|Ottawa|CAD|English|North America
Kilkenny|Ireland|Dublin|EUR|English|Europe
Roskilde|Denmark|Copenhagen|DKK|Danish|Europe
Oulu|Finland|Helsinki|EUR|Finnish|Europe
Maastricht|Netherlands|Amsterdam|EUR|Dutch|Europe
Liege|Belgium|Brussels|EUR|Dutch/Flemish|Europe
Lucerne|Switzerland|Bern|CHF|German/Swiss German|Europe
Linz|Austria|Vienna|EUR|German|Europe
Poznan|Poland|Warsaw|PLN|Polish|Europe
Brno|Czechia|Prague|CZK|Czech|Europe
Zilina|Slovakia|Bratislava|EUR|Slovak|Europe
Miskolc|Hungary|Budapest|HUF|Hungarian|Europe
Constanta|Romania|Bucharest|RON|Romanian|Europe
Corinth|Greece|Athens|EUR|Greek|Europe
Zadar|Croatia|Zagreb|EUR|Croatian|Europe
Kragujevac|Serbia|Belgrade|RSD|Serbian|Europe
Kranj|Slovenia|Ljubljana|EUR|Slovenian|Europe
Panevezys|Lithuania|Vilnius|EUR|Lithuanian|Europe
Viljandi|Estonia|Tallinn|EUR|Estonian|Europe
Ventspils|Latvia|Riga|EUR|Latvian|Europe
Dnipro|Ukraine|Kyiv|UAH|Ukrainian|Europe
Hofn|Iceland|Reykjavik|ISK|Icelandic|Europe
Ohrid|North Macedonia|Skopje|MKD|Macedonian|Europe
Ushuaia|Argentina|Buenos Aires|ARS|Spanish|South America
Iquitos|Peru|Lima|PEN|Spanish|South America
Concepcion|Chile|Santiago|CLP|Spanish|South America
Cartagena de Indias|Colombia|Bogota|COP|Spanish|South America
Loja|Ecuador|Quito|USD|Spanish|South America
Colonia del Sacramento|Uruguay|Montevideo|UYU|Spanish|South America
Ciudad del Este|Paraguay|Asuncion|PYG|Spanish/Guarani|South America
Maracaibo|Venezuela|Caracas|VES|Spanish|South America
Port Antonio|Jamaica|Kingston|JMD|English/Jamaican Patois|North America
Cienfuegos|Cuba|Havana|CUP|Spanish|North America
Punta Cana|Dominican Republic|Santo Domingo|DOP|Spanish|North America
San Pedro Sula|Honduras|Tegucigalpa|HNL|Spanish|North America
Quetzaltenango|Guatemala|Guatemala City|GTQ|Spanish|North America
Puerto Limon|Costa Rica|San Jose|CRC|Spanish|North America
Lumbini|Nepal|Kathmandu|NPR|Nepali|Asia
Kolkata|India|New Delhi|INR|Hindi|Asia
Faisalabad|Pakistan|Islamabad|PKR|Urdu/Punjabi|Asia
Khulna|Bangladesh|Dhaka|BDT|Bengali/Bangla|Asia
Chiang Rai|Thailand|Bangkok|THB|Thai|Asia
Siem Reap|Cambodia|Phnom Penh|KHR|Khmer|Asia
Malacca|Malaysia|Kuala Lumpur|MYR|Malay/Bahasa Malaysia|Asia
Baguio|Philippines|Manila|PHP|Filipino/Tagalog|Asia
Namangan|Uzbekistan|Tashkent|UZS|Uzbek|Asia
Mazar-i-Sharif|Afghanistan|Kabul|AFN|Dari/Pashto|Asia
Mashhad|Iran|Tehran|IRR|Persian/Farsi|Asia
Karbala|Iraq|Baghdad|IQD|Arabic|Asia
Dammam|Saudi Arabia|Riyadh|SAR|Arabic|Asia
Dubai|United Arab Emirates|Abu Dhabi|AED|Arabic|Asia
Petra|Jordan|Amman|JOD|Arabic|Asia
Tyre|Lebanon|Beirut|LBP|Arabic|Asia
Hama|Syria|Damascus|SYP|Arabic|Asia
Erdenet|Mongolia|Ulaanbaatar|MNT|Mongolian|Asia
Tangier|Morocco|Rabat|MAD|Arabic|Africa
Tlemcen|Algeria|Algiers|DZD|Arabic|Africa
Hammamet|Tunisia|Tunis|TND|Arabic|Africa
Eldoret|Kenya|Nairobi|KES|Swahili/Kiswahili|Africa
Morogoro|Tanzania|Dodoma|TZS|Swahili/Kiswahili|Africa
Mbarara|Uganda|Kampala|UGX|English/Swahili/Luganda|Africa
Cape Coast|Ghana|Accra|GHS|English/Akan/Twi|Africa
Port Harcourt|Nigeria|Abuja|NGN|English/Hausa|Africa
Kabwe|Zambia|Lusaka|ZMW|English/Bemba|Africa
Lalibela|Ethiopia|Addis Ababa|ETB|Amharic/Oromo|Africa
Benguela|Angola|Luanda|AOA|Portuguese|Africa
Douala|Cameroon|Yaounde|XAF|French|Africa
Ziguinchor|Senegal|Dakar|XOF|French/Wolof|Africa
Timbuktu|Mali|Bamako|XOF|Bambara/French|Africa
Abidjan|Ivory Coast|Yamoussoukro|XOF|French|Africa
Mandalay|Myanmar|Naypyidaw|MMK|Burmese|Asia
Queenstown|New Zealand|Wellington|NZD|English|Oceania
Nadi|Fiji|Suva|FJD|English/Fijian|Oceania
Lae|Papua New Guinea|Port Moresby|PGK|Tok Pisin/English|Oceania
Luang Prabang|Laos|Vientiane|LAK|Lao|Asia
Salalah|Oman|Muscat|OMR|Arabic|Asia
Gomel|Belarus|Minsk|BYN|Russian/Belarusian|Europe
Mostar|Bosnia and Herzegovina|Sarajevo|BAM|Bosnian|Europe
Durres|Albania|Tirana|ALL|Albanian|Europe"""

BIRDS="""penguin flamingo sparrow parrot emu owl pelican peacock ostrich toucan crane hawk raven swan duck turkey pigeon goose woodpecker seagull falcon robin eagle hummingbird""".split()
MAMMALS="""tiger lion giraffe zebra elephant wolf bear panda koala rhinoceros hippopotamus camel sheep cow horse goat donkey cat dog fox leopard buffalo cheetah hyena""".split()
COLD="""crocodile alligator iguana gecko tortoise chameleon cobra python viper anaconda rattlesnake boa newt salamander toad frog axolotl bullfrog tadpole caiman turtle skink lizard tuatara""".split()
INSECTS="""ant bee wasp butterfly moth grasshopper cricket beetle mosquito dragonfly cockroach ladybug termite flea mantis firefly cicada hornet aphid locust earwig weevil bumblebee housefly""".split()


FISH="carp goldfish cod trout guppy tilapia haddock flounder perch pike salmon herring sardine anchovy catfish clownfish angelfish barracuda eel seahorse halibut sturgeon zebrafish snapper".split()


CLUES="""flightless bird that waddles on Antarctic ice|big cat with black stripes on orange fur
pink wading bird often seen standing on one leg|big cat whose male has a mane
small brown bird called a house sparrow|tallest living land animal
colorful hooked-bill bird known for mimicking human speech|African equid with black and white stripes
large Australian flightless bird on the national coat of arms|largest living land animal with a trunk
nocturnal bird that hoots|wild canid that howls in packs
waterbird with a giant throat pouch|large mammal called a grizzly
male bird that fans a train of eyespot feathers|black and white bamboo-eating bear
largest living bird|Australian marsupial that eats eucalyptus leaves
tropical bird with a huge colorful beak|thick-skinned mammal with a horn on its nose
long-necked bird called a sandhill crane|large river mammal called a hippo
bird of prey called a red-tailed hawk|desert mammal with humps
black bird in Poe's poem about Nevermore|woolly farm animal that bleats
white waterbird with a long curved neck|female domestic cattle animal
waterbird that quacks|domestic equine animal that neighs
bird traditionally served at American Thanksgiving|farm animal with horns that gives goat milk
bird once used to carry messages as a homing pigeon|domestic equine animal that brays
waterbird that honks|domestic animal that purrs and meows
bird that drills holes in tree trunks|domestic animal that barks
coastal bird commonly called a gull|bushy-tailed wild canid known for its red coat
fast diving bird called a peregrine|big cat called a snow leopard
bird called a European robin|African bovine called a Cape buffalo
bird called a bald eagle|fastest land mammal
tiny bird that hovers while sipping nectar|African carnivore known for its laughing call
social insect that builds anthills|large reptile called a Nile crocodile
insect that makes honey in a hive|broad-snouted reptile common in Florida swamps
stinging insect called a paper wasp|large green lizard with a dewlap called an iguana
winged insect that emerges from a chrysalis|small lizard that climbs glass with sticky toes
nocturnal insect attracted to lamps with scaly wings|land reptile with a domed shell
jumping insect called a grasshopper|color-changing lizard with independently moving eyes
insect that chirps by rubbing its wings together|snake that spreads its hood
insect with hardened forewings called a beetle|large constrictor called a reticulated python
bloodsucking flying insect that transmits malaria|snake called a pit viper
insect with two pairs of long wings that hunts above ponds|giant South American aquatic constrictor
household insect called a cockroach|snake with a rattle on its tail
red beetle with black spots|snake called a boa constrictor
insect that builds termite mounds|small amphibian called a newt
jumping parasite found on dogs called a flea|amphibian called a fire salamander
insect with folded praying forelegs|warty amphibian called a toad
insect that glows at night|amphibian that croaks and leaps at ponds
insect that emerges in 17-year cycles|Mexican amphibian with feathery external gills
large wasp called a hornet|amphibian called an American bullfrog
small plant sap insect called an aphid|larval frog before limb development
swarming migratory grasshopper|South American crocodilian called a caiman
insect with pincers at the end of its abdomen|shelled reptile called a box turtle
snout beetle that attacks cotton|smooth-scaled lizard called a blue-tongued skink
fuzzy pollinating insect called a bumblebee|reptile called a common wall lizard
common fly found inside houses|New Zealand reptile called a tuatara""".splitlines()


def make_rows():
    rng=random.Random(2315)
    rows=[]
    def pair(rel,split,i,items):
        for concept,answer,q in items:
            rows.append(dict(id=len(rows),pair=len(rows)//2,rel=rel,split=split,
                             template=i%2,country=concept,answer=answer.split("/")[0],
                             aliases=answer.split("/"),question=q))
    facts=[line.split("|") for line in GEO.splitlines()]
    for rel,k,label in [("capital",2,"capital city"),("currency",3,"ISO 4217 currency code"),
                        ("language",4,"main language"),("continent",5,"continent")]:
        for split,block in [("dev",facts[:16]),("test",facts[16:])]:
            # Pair within each split, before generation. Avoid shared answer aliases.
            pool=block.copy()
            for _ in range(500):
                rng.shuffle(pool)
                if rel=="continent":
                    pool.sort(key=lambda f:f[k])
                    pool=[v for p in zip(pool[:len(pool)//2],pool[len(pool)//2:]) for v in p]
                if all(set(a[k].split("/")).isdisjoint(b[k].split("/")) for a,b in zip(pool[::2],pool[1::2])):
                    break
            else:
                raise ValueError(rel)
            for i,(a,b) in enumerate(zip(pool[::2],pool[1::2])):
                def item(f):
                    q=(f"Consider the country containing {f[0]}. Give {label} for that country."
                       if i%2 else f"Give the {label} of the country containing the city of {f[0]}.")
                    hint=" Use the three-letter code for the money, e.g. USD for US dollars." if rel=="currency" else ""
                    return f[1],f[k],q+hint+" Reply with the answer only."
                pair(rel,split,i,[item(a),item(b)])
    for i,(bird,animal) in enumerate(zip(BIRDS+INSECTS,MAMMALS+COLD)):
        split="dev" if i%6==0 else "test"
        def legs(name,n):
            clue=CLUES[i].split("|")[int(name==animal)]
            q=(f"How many legs does the {clue} have?" if i%2 else
               f"Give the normal number of legs of the {clue}.")
            return name,str(n),q+" Reply with a single digit."
        pair("legs",split,i,[legs(bird,2 if i<24 else 6),
                            legs(animal,0 if animal in "cobra python viper anaconda rattlesnake boa tadpole".split() else 4)])
        def category(n,cls,ans):
            q=(f"Is the vertebrate class containing the {n} warm-blooded or cold-blooded?" if i%2 else
               f"Consider the biological class of a {n}. Is this class warm-blooded or cold-blooded?")
            return cls,ans,q+" Answer warm or cold only."
        cold=(COLD+FISH)[i]
        cls="fish" if i>=24 else ("amphibian" if cold in "newt salamander toad frog axolotl bullfrog tadpole".split() else "reptile")
        pair("class",split,i,[category((BIRDS+MAMMALS)[i],"bird" if i<24 else "mammal","warm"),
                              category(cold,cls,"cold")])
        names=["Alice","Bob","Carol","David"] if split=="test" else ["Eve","Frank","Grace","Henry"]
        def shuffle(a):
            return rng.sample(a,4)
        letters,objects,colors=map(shuffle,["KLMN","coin ring key book".split(),"red green yellow blue".split()])
        facts=[]
        for n,l,o,c in zip(names,letters,objects,colors):
            facts.extend([f"{n} has locker {l}.",f"Locker {l} contains a {o}.",f"The {o} is {c}."])
        rng.shuffle(facts)
        def locker(j):
            q=(f"What color is the object in {names[j]}'s locker?" if i%2 else
               f"Give the color of the item in the locker assigned to {names[j]}.")
            return objects[j],colors[j]," ".join(facts)+" "+q+" Reply with the color only."
        pair("locker",split,i,[locker(0),locker(1)])
    return rows


def qualify(rows):
    stats={}
    jobs=[]
    for a,b in zip(rows[::2],rows[1::2]):
        key=a["rel"]+"_"+a["split"]
        st=stats.setdefault(key,dict(n=0,correct=0))
        st["n"]+=1
        if a["ok"] and b["ok"]:
            st["correct"]+=1
            if a["split"]=="test":
                if (a["pair"]//2)%2:
                    a,b=b,a
                jobs.append(dict(source=a["id"],donor=b["id"],pair=a["pair"],rel=a["rel"],template=a["template"]))
    for st in stats.values():
        st["passed"]=5*st["correct"]>=4*st["n"]
    return stats,[j for j in jobs if stats[j["rel"]+"_test"]["passed"]]


def hit(raw,r):
    aliases=r["aliases"]+{"Washington":["Washington DC","Washington, D.C.","Washington D.C."],
        "Kyiv":["Kiev"],"Ulaanbaatar":["Ulan Bator"],"Naypyidaw":["Nay Pyi Taw"],
        "Lao":["Laotian"],"Swahili":["Kiswahili"]}.get(r["answer"],[])
    return norm(raw) in {norm(v) for v in aliases}


@torch.no_grad()
def prepare(s,root,rows=None):
    if rows is None:
        rows=make_rows()
    batches=defaultdict(list)
    for r in rows:
        _,enc=encode_prompt(s.tok,r["question"],s.style)
        r["ids"]=enc.input_ids[0].tolist()
        batches[len(r["ids"])].append(r)
    count=0
    for group in batches.values():
        for i in range(0,len(group),16):
            chunk=group[i:i+16]
            x=torch.tensor([r["ids"] for r in chunk],device="cuda")
            y=s.model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,
                               max_new_tokens=8,pad_token_id=s.tok.eos_token_id)
            for r,raw in zip(chunk,s.tok.batch_decode(y[:,x.size(1):],skip_special_tokens=True)):
                r.update(raw=raw,ok=hit(raw,r))
            count+=len(chunk)
            logging.info("Behavior %d/%d",count,len(rows))
    stats,jobs=qualify(rows)
    atomic_json(root/"behavior.json",dict(stats=stats,rows=rows,jobs=jobs))
    logging.info("Gate %s",stats)
    return rows,jobs
