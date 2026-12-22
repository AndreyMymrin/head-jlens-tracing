"""State and pathway interventions for Qwen3.5 L24 plus dose and replication."""
from contextlib import ExitStack
import json
import logging
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .cooperate import (A,B,align,atomic_json,digest,endpoints,forward,journal,last,
                        margin,project,replace,sequence)
from .crossed_data import correct
from .crossed_fit import fit_chunk
from .independent import prepare
from .specificity import ALPHAS, variants
from .value_audit import OPP,CTRL,conditions

M,H,J=OPP
KEYS={t[:2] for t in [A,B,*OPP,*CTRL]}
SIZE=18
FIELDS=("q","k","v","decay","update","gate")


def score(rec,axes,idx,i):
    return [((F.normalize(axes[t][idx],dim=-1))@(last(rec,t)[i]-last(rec,t)[-1])).tolist()
            for t in OPP]


def observe(model,s,x,pack):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    block=model.layers[24].linear_attn
    original=hf.torch_chunk_gated_delta_rule
    seen={}
    def call(q,k,v,*args,**kwargs):
        if seen.get("active"):
            hs=[H[2],J[2]]
            ks=[i*q.shape[2]//v.shape[2] for i in hs]
            seen["parts"]=[q[:,:,ks],k[:,:,ks],v[:,:,hs],kwargs["g"][:,:,hs],kwargs["beta"][:,:,hs]]
        return original(q,k,v,*args,**kwargs)
    def start(*args):
        seen["active"]=True
    def end(*args):
        seen["active"]=False
    def gate(_,args,out):
        seen["z"]=out.reshape(len(pack),x.size(1),32,-1)[:,:,[H[2],J[2]]]
    with ExitStack() as stack:
        stack.callback(block.register_forward_pre_hook(start).remove)
        stack.callback(block.register_forward_hook(end).remove)
        stack.callback(block.in_proj_z.register_forward_hook(gate).remove)
        with patch.object(hf,"torch_chunk_gated_delta_rule",call):
            _,_,rec=forward(model,s,x,pack,KEYS)
    return rec,seen["parts"]+[seen["z"]]


def recurrence(inputs,state=None):
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
    q,k,v,g,b=inputs[:5]
    return torch_recurrent_gated_delta_rule(q,k,v,g=g,beta=b,initial_state=state,
            output_final_state=True,use_qk_l2norm_in_kernel=True)


def history(parts,drop=None):
    seq=[v[-1:,:-1].clone() for v in parts]
    if drop:
        # Identity state transition at the indicated prefix positions.
        seq[3][:,drop]=0
        seq[4][:,drop]=0
    return recurrence(seq)[1]


def trace(model,s,x,parts,donor,rec,a,axes,idx,ids,j,write):
    norm=model.layers[24].linear_attn.norm
    clean=history(parts)
    histories={"native":clean,"empty":torch.zeros_like(clean),"donor":history(donor)}
    for group in ("entity","chat_suffix","relation","question_suffix"):
        pos=[i for i in a["groups"][group] if i<x.size(1)-1]
        histories["skip_"+group]=history(parts,pos)
    names=[]
    inputs=[]
    states=[]
    for label,i in [("clean",-1),("remove",0),("zero",1)]:
        for key,state in histories.items():
            modes=["full"]
            if key=="native" and i>=0:
                modes+=list(FIELDS)+["without_"+f for f in FIELDS]
            for mode in modes:
                ids0=[i if mode=="full" or mode==f or (mode.startswith("without_") and
                       mode!="without_"+f) else -1 for f in FIELDS]
                inputs.append([p[k,-1] for p,k in zip(parts,ids0)])
                names.append((label,key,mode,i))
                states.append(state)
    packed=[torch.stack(t)[:,None] for t in zip(*inputs)]
    values,_=recurrence(packed,torch.cat(states))
    z=norm(values.reshape(-1,values.size(-1)),packed[-1].reshape(-1,values.size(-1))).reshape(len(names),2,-1)
    for start in range(0,len(names),16):
        batch=z[start:start+16]
        jobs=[replace(H,v[:1])+replace(J,v[1:]) for v in batch]
        logits,_,_=forward(model,s,x,jobs+[[]]*(SIZE-len(jobs)))
        m=margin(logits,ids)
        for k,(label,key,mode,i) in enumerate(names[start:start+16]):
            out=[]
            for h,t in enumerate([H,J]):
                ref=last(rec,t)
                dv=batch[k,h].float()-ref[-1]
                g=F.normalize(axes[t][idx],dim=-1)
                out.append(dict(scores=(g@dv).tolist(),norm=float(dv.norm()),
                                native_distance=float((batch[k,h].float()-ref[i]).norm())))
            write(dict(**j,edit=label,state=key,mode=mode,heads=out,delta=float(m[k]-m[-1])))


def bypass(model,s,x,donor_x,donor,edit,axes,idx,ids,j,write):
    block=model.layers[23]
    residual=[]
    def record(_,args,kwargs):
        z=args[0] if args else kwargs['hidden_states']
        residual.append(z[0,-1].clone())
    with ExitStack() as stack:
        stack.callback(block.register_forward_pre_hook(record,with_kwargs=True).remove)
        forward(model,s,donor_x,[[]])
    others=[(23,"h",i) for i in range(16) if i!=B[2]]
    pool=[replace(t,last(donor,t)[:1])[0] for t in others]
    def swap(_,args,kwargs):
        z=(args[0] if args else kwargs['hidden_states']).clone()
        z[0,-1]=residual[0]
        return ((z,*args[1:]),kwargs) if args else (args,dict(kwargs,hidden_states=z))
    pack=[edit,edit+pool]+[edit+[v] for v in pool]+[edit]
    with ExitStack() as stack:
        stack.callback(block.register_forward_pre_hook(swap,with_kwargs=True).remove)
        logits,_,data=forward(model,s,x,pack,KEYS)
    m=margin(logits,ids)
    for i,source in enumerate(["residual","other_heads",*others]):
        write(dict(**j,edit="remove",state="bypass",mode=source,
                   scores=score(data,axes,idx,i),delta=float(m[i]-m[-1])))


def repairs(rec,i,t,axes,idx,seed):
    z=last(rec,t)
    return variants(z[-1:]-z[i:i+1],axes[t][idx[:2]],axes[t][idx[2:]],seed)


def serial(model,s,x,edits,rec,axes,idx,ids,j,write):
    for i,edit in enumerate(edits):
        pack=[]
        for t in [M,(22,"m",0)]:
            if t==M:
                data=rec
            else:
                _,_,data=forward(model,s,x,edits+[[]]*(SIZE-len(edits)),[t[:2]])
            for mode,d in repairs(data,i,t,axes,idx,450+j["source"]).items():
                pack.append((t,mode,edit+replace(t,last(data,t)[i:i+1]+d)))
        for start in range(0,len(pack),16):
            chunk=pack[start:start+16]
            logits,_,result=forward(model,s,x,[r[2] for r in chunk]+[edit]*(17-len(chunk))+[[]],KEYS)
            m=margin(logits,ids)
            for k,(t,mode,_) in enumerate(chunk):
                write(dict(**j,edit=["remove","zero","country"][i],site=t,mode=mode,
                           scores=score(result,axes,idx,k),natural=score(result,axes,idx,-2),
                           removed=float(m[-2]-m[k])))


def likelihood(model,s,x,jobs,answer):
    # Keep hooks at the last prompt position during teacher forcing.
    tokens=s.tok.encode(answer,add_special_tokens=False)
    prefix=x
    ll=0
    fixed=[[(t,[x.size(1)-1],v) for t,_,v in edits] for edits in jobs]
    for token in tokens:
        logits,_,_=forward(model,s,prefix,fixed)
        ll=ll+logits.log_softmax(-1)[:,token]
        prefix=torch.cat([prefix,x.new_tensor([[token]])],1)
    return ll


def dose(model,s,x,a,b,opts,z,axes,idx,ids,j,write):
    alpha=list(ALPHAS)
    edits=[replace(B,z+t*(opts["country"]-z)) for t in alpha]
    edits+=[replace(B,opts["remove"]),replace(B,opts["zero"])]
    labels=alpha+["remove","zero"]
    _,_,data=forward(model,s,x,edits+[[]]*(SIZE-len(edits)),KEYS)
    for i,edit in enumerate(edits):
        moves={t:repairs(data,i,t,axes,idx,2312+j["source"]*100+t[2]) for t in [H,J]}
        pack=[edit]
        modes=["natural",*moves[H]]
        for mode in modes[1:]:
            v=list(edit)
            for t in [H,J]:
                v+=replace(t,last(data,t)[i:i+1]+moves[t][mode])
            pack.append(v)
        pack.append(edit+sum([replace(t,last(data,t)[-1:]) for t in CTRL[1:]],[]))
        modes.append("control")
        pack+=[[]]*(SIZE-len(pack))
        pred,raw,_=forward(model,s,x,pack,generate=True)
        m=margin(pred,ids)
        src=likelihood(model,s,x,pack,a["answer"])
        dst=likelihood(model,s,x,pack,b["answer"])
        for k,mode in enumerate(modes):
            write(dict(**j,alpha=labels[i],mode=mode,delta=float(m[k]-m[-1]),
                       removed=float(m[0]-m[k]),source_ll=float(src[k]),target_ll=float(dst[k]),
                       clean_ll=float(dst[-1]-src[-1]),ll_shift=float(dst[k]-src[k]-dst[-1]+src[-1]),
                       raw=raw[k],baseline=raw[-1],source_hit=correct(raw[k],a["answer"]),
                       target_hit=correct(raw[k],b["answer"]),clean_ok=correct(raw[-1],a["answer"]),
                       scores=score(data,axes,idx,i)))


@torch.no_grad()
def process(model,s,axes,words,rows,j,write_trace,write_serial,write_dose):
    a,b=rows[j["source"]],rows[j["donor"]]
    if not (a["ok"] and b["ok"] and a["split"]==b["split"]==j["split"]):
        raise ValueError("Invalid pair")
    ids,rival=endpoints(s.tok,a,b["answer"],rows)
    if rival!=b["answer"]:
        logging.info("Skipped shared initial token %s",a["country"])
        return
    idx=[words.index(w) for w in [a["country"],b["country"],a["answer"],b["answer"]]]
    x=sequence(a)
    clean,_=observe(model,s,x,[[]]*SIZE)
    donor,parts_d=observe(model,s,sequence(b),[[]]*SIZE)
    order=align(a,b)
    if min(order)<0:
        raise ValueError("Invalid alignment")
    patch=[(A,list(range(len(order))),donor[A[:2]][0,order,A[2]])]
    _,_,sent=forward(model,s,x,[patch]+[[]]*(SIZE-1),[B[:2]])
    z=last(clean,B)[:1]
    opts=conditions(z,last(sent,B)[:1],last(donor,B)[:1],axes[B][idx[:2]],2312+j["source"])
    edits=[replace(B,opts[k]) for k in ("remove","zero","country")]
    rec,parts=observe(model,s,x,edits+[[]]*(SIZE-len(edits)))
    trace(model,s,x,parts,parts_d,rec,a,axes,idx,ids,j,write_trace)
    bypass(model,s,x,sequence(b),donor,edits[0],axes,idx,ids,j,write_trace)
    serial(model,s,x,edits,rec,axes,idx,ids,j,write_serial)
    dose(model,s,x,a,b,opts,z,axes,idx,ids,j,write_dose)


def run(model,s,prompts,widths,args,root,status):
    base=args.panel_run
    def read(name):
        return json.loads((base/(name+".json")).read_bytes())
    if read("status")["status"]!="crossed_complete" or read("protocol")["revision"]!=json.loads(
            (root/"protocol.json").read_bytes())["revision"]:
        raise ValueError("Invalid reference")
    old=read("gate")["rows"]
    prior=[j for j in read("design")["primary"] if j["split"]=="test"]
    status("independent_gate")
    fresh,jobs=prepare(s,old,root)
    words=list(dict.fromkeys(w for r in fresh for w in (r["country"],r["answer"])))
    sites=[B,*OPP,(22,"m",0)]
    atomic_json(root/"design.json",dict(old=old,prior=prior,words=words,sites=sites,
        primary="L24H23+L24H30 paired country minus mean random removal under B removal, negative",
        outputs=["source country","donor country","source answer","donor answer"],alpha=ALPHAS))
    with ExitStack() as stack:
        writers=[stack.enter_context(journal(root,k)) for k in ("trace","serial","dose")]
        if jobs:
            status("independent_fit")
            W=s.model.lm_head.weight.detach()
            u=torch.stack([W[s.tok.encode(" "+w,add_special_tokens=False)].float().mean(0)
                           for w in words])*(1+s.model.model.norm.weight.detach().float())
            fit=fit_chunk(model,prompts,u,widths,8)
            axes={t:fit[t[:2]][0,:,t[2]].cuda() for t in sites}
            del fit
            torch.save({k:v.cpu() for k,v in axes.items()},root/"independent_axes.pt")
        for split,rows,sample in [("independent",fresh,jobs),("test",old,prior)]:
            status(split)
            if split=="test":
                words=read("words")["words"]
                data=torch.load(base/"crossed_maps.pt",map_location="cpu",weights_only=True)
                axes={t:data[t[:2]][0,:,t[2]].cuda() for t in sites}
                del data
            for i,j in enumerate(sample,1):
                process(model,s,axes,words,rows,j,*writers)
                logging.info("%s %d/%d done",split,i,len(sample))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
