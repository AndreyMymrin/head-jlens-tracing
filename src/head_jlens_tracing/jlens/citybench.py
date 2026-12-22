"""Cross-city validation of residual and component predictors for Qwen3.5-9B."""
import json
import logging
from contextlib import ExitStack
from pathlib import Path

import torch

from .global_scan import (atomic_json, capture, components, donors, encode_prompt,
                          hit, mixer, qualify, scan_batch, scenes, TASKS, clean)

CITIES = """Tamale|Takoradi
Mosul|Erbil
Christchurch|Dunedin
Salto|Paysandu
Odense|Aalborg
Constantine|Annaba
Timisoara|Brasov
Isfahan|Tabriz
Innsbruck|Graz
Da Nang|Haiphong
Mutare|Gweru
Herat|Jalalabad
Maracay|Barquisimeto
Klaipeda|Siauliai
Arequipa|Trujillo
Davao City|Quezon City
Bukhara|Khiva
Szeged|Pecs
Dubrovnik|Rijeka
Vina del Mar|Antofagasta
Phuket|Pattaya
Sidon|Baalbek
Cali|Barranquilla
Shymkent|Karaganda
Bruges|Ghent
Irbid|Zarqa
Plovdiv|Burgas
Lviv|Kharkiv
Patras|Heraklion
Presov|Nitra
Lahore|Peshawar
Liepaja|Daugavpils
Santiago de Cuba|Camaguey
Mwanza|Zanzibar City
Kaolack|Thies
Kitwe|Livingstone
Khulna|Sylhet
Rosario|Mendoza
Kuching|Ipoh
Geneva|Basel
Cuenca|Manta
Eindhoven|Utrecht
Kisumu|Nakuru
Narva|Parnu
Kano|Ibadan
Celje|Koper
Galway|Limerick
Bahir Dar|Mekelle
Homs|Latakia
Mecca|Medina
Biratnagar|Birgunj
Tampere|Espoo
Keflavik|Husavik
Gdansk|Wroclaw
Marrakesh|Fez
Sousse|Kairouan
Nis|Subotica
Trondheim|Stavanger
Jinja|Gulu
Negril|Ocho Rios""".splitlines()


def dataset():
    base = scenes()
    rows = []
    for i,(r,names) in enumerate(zip(base,CITIES,strict=True)):
        old,country,capital = r["labels"]
        for city in [*names.split("|"),old]:
            assert city != capital
            rows.append(dict(split=r["split"],country=i,labels=[city,country,capital],
                             questions=[q.replace(old,city) for q in r["questions"]]))
    return rows


def gate(s,root):
    rows = dataset()
    xs = []
    cache = {}
    for i,r in enumerate(rows):
        seq = [encode_prompt(s.tok,q,s.style)[1].input_ids.cuda() for q in r["questions"]]
        xs.append(seq)
        for q,x in zip(r["questions"],seq):
            if q not in cache:
                cache[q] = s.answer(x)
        labels = [r["labels"][1]]+[r["labels"][2]]*2
        raw = [cache[q] for q in r["questions"]]
        r.update(raw=raw,ok=[hit(a,b) for a,b in zip(raw,labels)],
                 lengths=[x.size(1) for x in seq],
                 initial=[s.tok.encode(y,add_special_tokens=False)[0] for y in labels])
        if i%15==14:
            logging.info("Behavior %d/180",i+1)
    gates = {part+task:qualify({i:dict(ok=r["ok"][t],answer=r["labels"][1+int(t>0)])
              for i,r in enumerate(rows) if r["split"]==part and i%3<(1 if t==1 else 2)})
             for part in ("dev","test") for t,task in enumerate(TASKS)}
    pairs = donors(rows)
    selected = {}
    for start in range(0,len(rows),3):
        options = []
        for i in [start,start+1]:
            if i not in pairs:
                continue
            same = next((k for k in range(start,start+3) if k!=i and all(rows[k]["ok"])
                         and rows[k]["lengths"][2]==rows[i]["lengths"][2]),None)
            options.append((same is None,i,same))
        if options:
            _,i,k = min(options)
            selected[i] = [pairs[i],k]
    atomic_json(root/"gate.json",dict(rows=rows,gates=gates,selected=selected))
    logging.info("Behavior %s selected=%d",gates,len(selected))
    if not all(g["eligible"] for g in gates.values()):
        raise ValueError("Behavioral gate failed")
    if any(sum(rows[i]["split"]==part for i in selected)<n for part,n in [("dev",5),("test",10)]):
        raise ValueError("Insufficient aligned pairs")
    return rows,xs,selected


def rfit(model,ids,u,batch=10):
    # Preserve the exact forward values. Only change the backward rule.
    def rms(mod,args,y):
        x = args[0].float()
        gain = (1+mod.weight.float())*torch.rsqrt(x.detach().square().mean(-1,True)+mod.eps)
        return y.detach()+((x-x.detach())*gain).to(y)
    def half(_,args,y):
        return y.detach()+(y-y.detach())*.5
    def silu(_,args,y):
        x = args[0]
        return y.detach()+(x-x.detach())*x.detach().sigmoid()
    acc = u.new_zeros(31,len(u),u.size(1))
    with ExitStack() as stack:
        for b in model.layers:
            for mod,fn in [(b.input_layernorm,rms),(b.post_attention_layernorm,rms),
                           (b.mlp.act_fn,silu),(b.mlp.down_proj,half)]:
                stack.callback(mod.register_forward_hook(fn).remove)
        for p,x in enumerate(ids[:4]):
            data = capture(model,x[:,:49].expand(batch,-1))
            for a in range(0,len(u),batch):
                g = torch.autograd.grad(data["B",31][:,16:48].float(),
                    [data["B",l] for l in range(31)],u[a:a+batch,None].expand(-1,32,-1),
                    retain_graph=a+batch<len(u))
                for l,v in enumerate(g):
                    acc[l,a:a+batch] += v[:,16:48].float().mean(1)/4
            del data,g
            logging.info("R fit %d/4",p+1)
    return acc


@torch.no_grad()
def features(model,x,maps,lenses,u,c,answer):
    data = capture(model,x,True)
    residual = torch.stack([data["B",l][0].float() for l in range(31)])
    scores = torch.einsum("lpd,mlcd->mlpc",residual,lenses)
    feats = []
    for (l,k),g in maps.items():
        z = data["z" if k=="h" else "mlp",l][0].reshape(x.size(1),g.size(2),-1).float()
        lens = torch.einsum("phd,bhd->bph",z,g[:,60+c]).mean(1).abs()
        read = torch.stack([u[c],answer])
        if k=="h":
            read = read@mixer(model.layers[l])[0].weight.detach().float()
        logit = torch.einsum("phd,bhd->bph",z,read.reshape(2,len(z[0]),-1))
        feats.append(torch.cat([lens,z.norm(dim=-1).mean(0,True),logit.mean(1).abs(),logit[:,-1].abs()]))
    return scores.cpu(),torch.cat(feats,1).cpu()


@torch.no_grad()
def patch(model,s,x,ys,maps,sites,answers):
    edits = {k:torch.stack(v) for k,v in zip(maps,zip(*(clean(model,y,maps).values() for y in ys)))}
    result = []
    for start in range(0,len(sites),64//len(ys)):
        jobs = [(*site,m) for site in sites[start:start+64//len(ys)] for m in range(len(ys))]
        v,top = scan_batch(model,s,x.repeat(len(jobs)+1,1),jobs,edits,
                           {(31,"b"):maps[31,"m"][0,:1,0]},answers)
        result.append(torch.stack([v[:-1,0]-v[-1,0],top[:-1].float()],1).reshape(-1,len(ys),2))
    return torch.cat(result).cpu()


def run(model,s,ids,widths,args,root,status):
    status("behavior")
    rows,xs,pairs = gate(s,root)
    base = Path(args.panel_run)
    words = json.loads((base/"words.json").read_text())
    assert words["words"][60:120]==[r["labels"][1] for r in rows[::3]]
    maps = torch.load(base/"maps.pt",map_location="cuda",weights_only=True)
    sites = components(maps)
    u = maps[31,"m"][0,60:120,0].contiguous()
    status("residual")
    r = rfit(model,ids,u)
    checkpoint = torch.load("/root/jpp9.pt",map_location="cpu",weights_only=True)
    jpp = torch.stack([u@checkpoint["parameters"]["jacobians"][l].to(u) for l in range(31)])
    j = torch.stack([maps[l,"m"][0,60:120,0] for l in range(31)])
    lenses = torch.stack([j,r,jpp])
    atomic_json(root/"design.json",dict(sites=sites,lenses=["J","R","Jpp"],
        predictors=["pooled","same","future","norm","country_logit","answer_logit","country_last","answer_last"]))
    status("features")
    gain = 1+s.model.model.norm.weight.detach().float()
    for i,row in enumerate(rows):
        if i%3==2:
            continue
        answer = s.model.lm_head.weight[row["initial"][2]].detach().float()*gain
        a,b = features(model,xs[i][2],maps,lenses,u,row["country"],answer)
        if not (a.isfinite().all() and b.isfinite().all()):
            raise ValueError("Nonfinite features")
        torch.save((a,b),root/f"features_{i}.pt")
    status("patch")
    for step,(i,(j,k)) in enumerate(pairs.items()):
        for t in ([0,1,2] if rows[i]["split"]=="dev" else [2]):
            ys = [xs[j][t]]
            if t==2 and k is not None:
                ys.append(xs[k][t])
            v = patch(model,s,xs[i][t],ys,maps,sites,[rows[h]["initial"][t] for h in (i,j)])
            if not v.isfinite().all():
                raise ValueError("Nonfinite patch")
            torch.save(v,root/f"patch_{i}_{t}.pt")
            logging.info("Patch %d/%d source=%d task=%s",step+1,len(pairs),i,TASKS[t])
