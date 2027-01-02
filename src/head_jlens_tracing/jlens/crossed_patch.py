"""Span-aligned prefill interventions and downstream recordings."""
from contextlib import ExitStack
from collections import defaultdict
import random

import torch
import torch.nn.functional as F

from .universal import mixer

SENDERS = [(0,"m",0),(1,"m",0),(2,"m",0),(20,"h",4),(23,"h",8),
           (23,"h",9),(24,"h",23),(24,"h",30),(26,"m",0),(29,"h",23)]
MASKS = ("entity","last_entity","all","outside")
TYPES = ("full","city","country","answer","city_country","joint","remainder",
         "unique_country","random","country_random","swap")


def senders():
    rng = random.Random(1812)
    controls = []
    for l in sorted({s[0] for s in SENDERS}):
        choices = [(l,"h",h) for h in range(16 if l%4==3 else 32) if (l,"h",h) not in SENDERS]
        controls.append(rng.choice(choices))
    return SENDERS+controls


def downstream(a,b):
    return (a[0],a[1]) < (b[0],b[1])


def align(a,b):
    # Outside the entity, align like semantic roles by relative offset.
    result = [-1]*len(a["ids"])
    for key,src in a["groups"].items():
        if key=="final" or not src:
            continue
        dst = b["groups"][key]
        for j,i in enumerate(src):
            if dst:
                result[i] = dst[((j+1)*len(dst)-1)//len(src)]
    result[-1] = len(b["ids"])-1
    return result


def positions(r,key):
    ent = r["groups"]["entity"]
    if key=="last_entity":
        return ent[-1:]
    if key=="all":
        return list(range(len(r["ids"])))
    if key=="outside":
        return sorted(set(positions(r,"all"))-set(ent))
    return r["groups"][key]


def basis(g):
    _,s,v = torch.linalg.svd(g.float(),full_matrices=False)
    return v[s>max(1e-6,float(s.max())*1e-5)]


def project(delta,g):
    q = basis(g)
    return (delta@q.T)@q


def decompose(z,y,axes,seed):
    # axes: city, country and target-relation answer, each source then donor.
    city,country,answer = F.normalize(axes.float(),dim=-1)
    g = torch.cat([city,country,answer])
    delta = y.float()-z.float()
    other = torch.cat([city,answer])
    unique = country-project(country,other)
    joint = project(delta,g)
    rnd = torch.randn(delta.shape,generator=torch.Generator().manual_seed(seed)).to(delta)
    c = z.float()@torch.linalg.pinv(country)
    effects = dict(full=delta,city=project(delta,city),country=project(delta,country),
                   answer=project(delta,answer),city_country=project(delta,g[:4]),joint=joint,
                   remainder=delta-joint,unique_country=project(delta,unique),
                   country_random=F.normalize(rnd,dim=-1)*project(delta,country).norm(dim=-1,keepdim=True),
                   random=F.normalize(rnd,dim=-1)*delta.norm(dim=-1,keepdim=True),
                   swap=(c.flip(-1)-c)@country)
    angles = {}
    for name,x in (("city",city),("answer",answer),("both",other)):
        cos = torch.linalg.svdvals(basis(country)@basis(x).T).clamp(0,1)
        angles[name] = torch.rad2deg(torch.acos(cos)).tolist()
    return effects,dict(gram=(g@g.T).tolist(),angles=angles,unique_rank=len(basis(unique)))


def plans(z,y,axes,a,b,site,masks,types):
    mapping = align(a,b)
    aligned = y[[max(0,i) for i in mapping]]
    effects,info = decompose(z,aligned,axes,1812+a["id"])
    jobs = []
    for mask in masks:
        idx = [i for i in positions(a,mask) if mapping[i]>=0]
        if not idx:
            continue
        for kind in types:
            delta = effects[kind][idx]
            value = (z[idx].float()+delta).to(z)
            jobs.append((dict(mask=mask,edit=kind,norm=float(delta.norm()),
                              applied=float((value.float()-z[idx].float()).norm())),
                         [(site,idx,value)]))
    return jobs,info


def intervene(raw,jobs,nh):
    z = raw.reshape(*raw.shape[:2],nh,-1).clone()
    for row,h,idx,value in jobs:
        if hasattr(value, "live"):
            value = value.live(z[-1,idx,h].float(), z[row,idx,h].float())
        elif callable(value):
            value = value(z[-1,idx,h].float())
        z[row,idx,h] = value.to(z)
    return z.reshape_as(raw)


@torch.no_grad()
def forward(model,s,x,jobs,record=(),generate=False):
    """One intervention list per row. Only modify the first call of each module."""
    by = defaultdict(list)
    for row,edits in enumerate(jobs):
        for (l,k,h),idx,value in edits:
            by[l,k].append((row,h,idx,value))
    captured = {}
    seen = set()
    def bind(stack,key):
        l,k = key
        block = model.layers[l]
        nh = 1 if k=="m" else (16 if l%4==3 else 32)
        def change(raw):
            if key in seen:
                return raw
            seen.add(key)
            if raw.size(1)!=x.size(1):
                raise ValueError("Unexpected prefill length")
            if key in by:
                raw = intervene(raw,by[key],nh)
            if key in record:
                captured[key] = raw.reshape(len(jobs),x.size(1),nh,-1).clone()
            return raw
        if k=="h":
            hook = mixer(block)[0].register_forward_pre_hook(lambda _,a:(change(a[0]),*a[1:]))
        else:
            hook = block.mlp.register_forward_hook(lambda _,a,y:change(y))
        stack.callback(hook.remove)
    ids = x.expand(len(jobs),-1)
    with ExitStack() as stack:
        for key in set(by)|set(record):
            bind(stack,key)
        if generate:
            out = s.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,
                    max_new_tokens=8,pad_token_id=s.tok.eos_token_id,return_dict_in_generate=True,
                    output_logits=True,use_cache=True)
            logits = out.logits[0].float()
            raw = s.tok.batch_decode(out.sequences[:,x.size(1):],skip_special_tokens=True)
        else:
            logits = s.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                             logits_to_keep=1).logits[:,-1].float()
            raw = [None]*len(jobs)
    if not logits.isfinite().all() or seen!=set(by)|set(record):
        raise ValueError("Invalid patched forward")
    return logits,raw,captured


def sequence(r):
    return torch.tensor([r["ids"]],device="cuda" if torch.cuda.is_available() else "cpu")


def axes_for(bank,idx,site):
    l,k,h = site
    return bank[l,k][0,idx,h].to("cuda" if torch.cuda.is_available() else "cpu").reshape(3,2,-1)


def labels(a,b,target):
    # Explicit donors have no city. Their entity axis is the country axis.
    return [a["entity"],b["entity"],a["country"],b["country"],a["answer"],target]


def margin(logits,ids):
    return logits[...,ids[1]]-logits[...,ids[0]]


def endpoints(tok,a,target,rows):
    first = lambda t: tok.encode(t,add_special_tokens=False)[0]
    src = first(a["answer"])
    for w in [target]+sorted({r["answer"] for r in rows if r["rel"]==a["rel"]}):
        if first(w)!=src:
            return [src,first(w)],w
    raise ValueError("No distinct competitor")
