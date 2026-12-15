"""Deterministic entity-disjoint factual reasoning panels."""
import calendar
import random

COUNTRIES = """Austria|Salzburg|Vienna
Belgium|Antwerp|Brussels
Bulgaria|Varna|Sofia
Croatia|Split|Zagreb
Denmark|Aarhus|Copenhagen
Finland|Turku|Helsinki
Greece|Thessaloniki|Athens
Hungary|Debrecen|Budapest
Ireland|Cork|Dublin
Norway|Bergen|Oslo
Poland|Krakow|Warsaw
Romania|Cluj-Napoca|Bucharest
Serbia|Novi Sad|Belgrade
Switzerland|Zurich|Bern
Ukraine|Odesa|Kyiv
Netherlands|Rotterdam|Amsterdam
Slovakia|Kosice|Bratislava
Slovenia|Maribor|Ljubljana
Estonia|Tartu|Tallinn
Latvia|Jurmala|Riga
Lithuania|Kaunas|Vilnius
Iceland|Akureyri|Reykjavik
Argentina|Mar del Plata|Buenos Aires
Chile|Valparaiso|Santiago
Colombia|Medellin|Bogota
Peru|Cusco|Lima
Ecuador|Guayaquil|Quito
Uruguay|Punta del Este|Montevideo
Venezuela|Maracaibo|Caracas
Cuba|Varadero|Havana
Jamaica|Montego Bay|Kingston
Morocco|Casablanca|Rabat
Nigeria|Lagos|Abuja
Kenya|Mombasa|Nairobi
Tanzania|Arusha|Dodoma
Ghana|Kumasi|Accra
Ethiopia|Gondar|Addis Ababa
Uganda|Entebbe|Kampala
Algeria|Oran|Algiers
Tunisia|Sfax|Tunis
Senegal|Touba|Dakar
Zimbabwe|Bulawayo|Harare
Zambia|Ndola|Lusaka
Thailand|Chiang Mai|Bangkok
Vietnam|Ho Chi Minh City|Hanoi
Philippines|Cebu City|Manila
Pakistan|Karachi|Islamabad
Bangladesh|Chittagong|Dhaka
Nepal|Pokhara|Kathmandu
Malaysia|Johor Bahru|Kuala Lumpur
Saudi Arabia|Jeddah|Riyadh
Iran|Shiraz|Tehran
Iraq|Basra|Baghdad
Jordan|Aqaba|Amman
Lebanon|Byblos|Beirut
Syria|Aleppo|Damascus
Afghanistan|Kandahar|Kabul
Kazakhstan|Almaty|Astana
Uzbekistan|Samarkand|Tashkent
New Zealand|Auckland|Wellington"""
ANIMALS = [
    ("bee","makes honey in a hive",6),("cat","meows and purrs",4),
    ("penguin","is a flightless Antarctic bird in a tuxedo",2),
    ("scorpion","has pincers and a curved stinging tail",8),
    ("snake","slithers and hisses with a forked tongue",0),
    ("butterfly","emerges from a chrysalis with colorful wings",6),
    ("spider","spins webs to catch flies",8),("ant","lives in an anthill",6),
    ("horse","neighs and gallops on hooves",4),("chicken","clucks and lays eggs",2),
    ("elephant","has a long trunk and tusks",4),("eagle","is the bald national bird of the United States",2)]
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def panels():
    rows = []
    def add(task,split,concept,question,answer):
        rows.append(dict(task=task,split=split,concept=concept,question=question,answer=str(answer)))
    countries = COUNTRIES.splitlines()
    random.Random(1512).shuffle(countries)
    for i,line in enumerate(countries):
        country,city,capital = line.split("|")
        for task,key in [("city",f"the country that contains the city of {city}"),("country",country)]:
            add(task,"dev" if i<20 else "test",country,
                f"What is the capital of {key}? Answer with the city name only.",capital)
    for i,(animal,clue,legs) in enumerate(ANIMALS):
        add("legs","dev" if i<6 else "test",animal,
            f"How many legs does the animal that {clue} normally have? Answer with digits only.",legs)
    for i in range(1,13):
        split = "dev" if i in (1,3,4,6,9,12) else "test"
        add("month",split,calendar.month_name[i],
            f"How many days are in month number {i} of a non-leap year? Answer with digits only.",
            calendar.monthrange(2025,i)[1])
        add("square",split,NUMBERS[i],
            f"What is the square of the number immediately after {NUMBERS[i-1]}? Answer with digits only.",i*i)
    return rows
