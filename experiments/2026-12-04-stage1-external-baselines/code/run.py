import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
FINAL=Path(os.environ.get('BASELINE_FINAL_DIR',ROOT.parent/'csd_final_integrated_20261204')).resolve()
sys.path.append(str(FINAL))
from trajectory import load,balanced

class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(34,96,2,batch_first=True)
        self.decoder=nn.GRU(2,96,2,batch_first=True)
        self.head=nn.Linear(96,6)
    def forward(self,x,a):
        _,h=self.encoder(x)
        z,_=self.decoder(a,h)
        return self.head(z).reshape(len(x),8,2,3)

class Config(dict):
    __getattr__=dict.__getitem__

class TFT(nn.Module):
    def __init__(self):
        super().__init__()
        from tft_adapt import TemporalFusionTransformer
        props=dict(num_static_numeric=1,num_historical_numeric=34,num_future_numeric=2,num_feature_predicted=2)
        model=SimpleNamespace(state_size=24,attention_heads=4,dropout=.05,lstm_layers=1,output_quantiles=[.05,.5,.95])
        self.net=TemporalFusionTransformer(Config(data_props=props,model=model,task_type='regression',target_window_start=None))
    def forward(self,x,a):
        batch=dict(static_feats_numeric=x.new_zeros(len(x),1),historical_ts_numeric=x,future_ts_numeric=a)
        return self.net(batch)['predicted_quantiles'].reshape(len(x),8,2,3)

def reserved():
    arrays={k:[] for k in ('sx','sa','sy','sp','st')}
    for f in sorted((FINAL/'reserved').glob('part*.npz')):
        with np.load(f) as z:
            if 'sx' not in z:continue
            for k in arrays:arrays[k].append(z[k])
    return [np.concatenate(v) for v in arrays.values()]

def run(arm,seed,fold=None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    xay,p,g,t=load();x,a,y=xay;y=y.transpose(1,2)
    tr=np.flatnonzero((g==0)&(t!=3));va=np.flatnonzero((g==1)&(t!=3)&y[:,3:,1].isfinite().any(1).cpu().numpy())
    if fold is not None:
        patients=np.unique(p[g==0]);np.random.default_rng(1203).shuffle(patients)
        held=np.isin(p[tr],patients[fold::3]);test=tr[held];tr=tr[~held]
        assert not set(p[tr])&set(p[test]) and not set(p[va])&set(p[test])
    assert not set(p[tr])&set(p[va])
    w=balanced(tr,p);vw=balanced(va,p)
    m=(TFT() if arm=='TFT' else GRU()).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    qs=x.new_tensor([.05,.5,.95])
    def prediction(xx,aa):
        return m(xx.clamp(-15,15),aa[:,:,:2].contiguous().clamp(-15,15))
    def objective(q,v):
        err=v.nan_to_num()[...,None]-q
        loss=torch.maximum(err*qs,err*(qs-1)).mean(-1)
        mask=v.isfinite()
        return (loss*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    with torch.no_grad():
        m.eval(); aa=a[tr[:5]].clone();v=prediction(x[tr[:5]],aa);aa[:,3:]+=3
        assert torch.allclose(v[:,:3],prediction(x[tr[:5]],aa)[:,:3],atol=2e-5)
    # Select a useful large physical batch from measured backward time, allowing 15% headroom.
    bench=[]
    for bs in ([1024] if fold is not None else ([512,1024,2048,4096] if arm=='TFT' else [1024,2048,4096,8192])):
        try:
            m.train();ix=tr[:bs];torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(2):
                torch.cuda.synchronize();start=time.monotonic()
                objective(prediction(x[ix],a[ix]),y[ix]).mean().backward()
                torch.cuda.synchronize();times.append(time.monotonic()-start);opt.zero_grad(set_to_none=True)
            peak=torch.cuda.max_memory_allocated()
            bench.append([bs,bs/times[-1],peak]);print('probe',bench[-1],flush=True)
            if peak>torch.cuda.get_device_properties(0).total_memory*.70:break
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
    assert bench
    maxspeed=max(r[1] for r in bench)
    bs=max(r[0] for r in bench if r[1]>=.85*maxspeed)
    # Preserve a minimum number of optimization steps for large batches.
    valbs=bs;bs=min(bs,1024);epochs=18
    best=math.inf;tag=f'{arm}_{seed}' if fold is None else f'oof_{arm}_{seed}_{fold}';curve=[]
    weights=None
    for ep in range(epochs):
        order=np.random.default_rng(seed*1000+ep).permutation(len(tr));m.train()
        for j in np.array_split(order,math.ceil(len(tr)/bs)):
            ix=tr[j];opt.zero_grad(set_to_none=True)
            (objective(prediction(x[ix],a[ix]),y[ix])*w[j]).mean().backward()
            nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
        m.eval()
        with torch.no_grad():
            dev=torch.cat([(prediction(x[i],a[i])[:,3:,1,1]-y[i,3:,1]).abs().nanmean(1) for i in np.array_split(va,math.ceil(len(va)/valbs))])
            score=(dev*vw).mean().item()*15
        curve.append(score)
        if score<best:
            best=score;weights={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};epoch=ep+1
        print(tag,ep+1,round(score,4),flush=True)
        if ep+1-epoch>=6:break
    m.load_state_dict(weights);torch.save(weights,ROOT/(tag+'.pt'));m.eval()
    if fold is None:
        xx,aa,_,_,_=reserved()
    else:
        with torch.no_grad():
            pred=torch.cat([prediction(x[ix],a[ix]).cpu() for ix in np.array_split(test,math.ceil(len(test)/2048))])
        np.savez_compressed(ROOT/(tag+'.npz'),idx=test,pred=pred.numpy())
    with torch.no_grad():
        def infer(hold):
            chunks=[]
            for start in range(0,len(xx),valbs):
                sl=slice(start,start+valbs);u=torch.from_numpy(xx[sl]).cuda();v=torch.from_numpy(aa[sl]).cuda()
                if hold:v=u[:,-1:,9:11].expand(-1,8,-1)
                chunks.append(prediction(u,v).cpu().numpy())
            return np.concatenate(chunks)
        if fold is None:
            np.savez_compressed(ROOT/(tag+'.npz'),pred=infer(False),hold=infer(True))
    meta=dict(seed=seed,epoch=epoch,curve=curve,batch=bs,probes=bench,parameters=sum(v.numel() for v in m.parameters()),fit_patients=len(np.unique(p[tr])),fit_episodes=len(tr),val_patients=len(np.unique(p[va])))
    (ROOT/(tag+'.json')).write_text(json.dumps(meta))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else None)
