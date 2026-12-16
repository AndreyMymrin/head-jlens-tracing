import torch,sys
torch.set_num_threads(1)
import json
import numpy as np
from pathlib import Path
p=Path(sys.argv[1])
g=json.loads((p/"gate.json").read_bytes())
d=json.loads((p/"city_report.json").read_bytes())

from retrospective import ranked

def load(s):return torch.load(p/(s+".pt"),weights_only=True)
sites=json.loads((p/'design.json').read_bytes())['sites']
names=np.array([f'L{l}H{h}' if k=='h' else f'L{l}MLP' for l,k,h in sites])
heads=np.array([k=='h' for l,k,h in sites])
def patch(i):return load(f'patch_{i}_2').numpy()
def ids(i):return g['rows'][i]['initial'][2]
def donor(i):return g['selected'][str(i)][0]
print('Site, mean absolute and signed cross margin changes, donor wins, optional same absolute change and source losses')
for part in ['test','controls']:
 ix=d[part]; x=np.stack([patch(i)[:,:1 if part=="test" else 2] for i in ix]); a=x[:,:,0,0]
 print(part,len(set(map(donor,ix))))
 for mask in [heads,~heads]:
  for j in np.argsort(-abs(a).mean(0)*mask)[:6]:
   print(names[j],round(abs(a[:,j]).mean(),2),round(a[:,j].mean(),2),int((x[:,j,0,1]==[ids(donor(i)) for i in ix]).sum()),'' if part=='test' else (round(abs(x[:,j,1,0]).mean(),2),int((x[:,j,1,1]!=[ids(i) for i in ix]).sum())))
rng=np.random.default_rng(16)
y=abs(np.stack([patch(i)[:,0,0] for i in d['test']]))
f=np.stack([load(f'features_{i}')[1].numpy() for i in d['dev']])
f=np.concatenate([f,abs(np.stack([patch(i)[:,0,0] for i in d['dev']]))[:,None]],1)
for mask in [heads & np.array([l<31 for l,k,h in sites]),heads]:
 X=f[:,:,mask];Y=y[:,mask]
 print("rho",mask.sum(), (ranked(X.mean(0))*ranked(Y.mean(0))).mean(-1).round(3))
 runs=np.stack([(ranked(X[rng.integers(20,size=20)].mean(0))*ranked(Y[rng.integers(40,size=40)].mean(0))).mean(-1) for _ in range(500)])
 for j,k in [(2,0),(2,6),(8,2)]:print('Bootstrap rho difference',j,k,np.quantile(runs[:,j]-runs[:,k],[.025,.975]).round(3))

for mode in ['mean','last']:
 rr=[]
 for i in range(60,180):
  if i%3==2: continue
  v=load(f'features_{i}')[0].numpy()
  b=v.mean(2) if mode=='mean' else v[:,:,-1]
  rr.append(1/(1+(b>b[:,:,i//3,None]).sum(-1)))
 r=np.stack(rr).reshape(40,2,3,31).mean(1)
 for sl in [slice(None),slice(10),slice(10,20),slice(20,None)]:
  a=r[:,:,sl].mean(2); diff=a[:,2]-a[:,0]
  print(mode,sl,a.mean(0).round(3),np.quantile(diff[rng.integers(40,size=(2000,40))].mean(1),[.025,.975]).round(3))
