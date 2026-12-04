"""Chronos-2 zero-shot with 34 historical channels and horizon-specific future dose prefixes."""
import json
import math
import sys
import time
from types import MethodType
import numpy as np
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.layers import GroupSelfAttention,AttentionOutput,MHA
from panels import panel
from run import ROOT,FINAL

def development():
    xs=[];actions=[];ys=[];patients=[];types=[]
    for f in sorted((FINAL.parent/'m1-two-stage.6SCqroTu/private_all').glob('shard_*.npz')):
        with np.load(f) as z,np.load(FINAL.parent/'m1-gru96.GGYSHJFU/private_all'/f.name) as new:
            keep=(z['eg']==0)&(z['typ']!=3)
            xs.append(new['pre'][keep]);actions.append(z['act'][keep,:,:2])
            ys.append(z['fy'][keep]);patients.append(z['ep'][keep]);types.append(z['typ'][keep])
    return [np.concatenate(v) for v in (xs,actions,ys,patients,types)]

def pack_groups(model,channels):
    # Preserve the model's within-episode channel attention while eliding the
    # identically masked off-diagonal blocks between independent episodes.
    def make_mask(groups,mask,dtype):
        b=len(groups)//channels
        flags=mask.reshape(b,channels,-1).transpose(1,2).reshape(-1,1,1,channels).to(dtype)
        return (1-flags)*torch.finfo(dtype).min
    def attend(self,hidden_states,attention_mask,output_attentions=False):
        assert not output_attentions
        n,t,d=hidden_states.shape
        blocks=hidden_states.reshape(-1,channels,t,d).transpose(1,2).reshape(-1,channels,d)
        delta=self.self_attention(self.layer_norm(blocks),mask=attention_mask,output_attentions=False)[0]
        out=(blocks+self.dropout(delta)).reshape(-1,t,channels,d).transpose(1,2).reshape(n,t,d)
        return AttentionOutput(hidden_states=out,attn_weights=None)
    encoder=model.encoder
    encoder._construct_and_invert_group_time_mask=make_mask
    def bounded_sdpa(self,q,k,v,mask):
        # CUDA's batch grid is bounded. Tiles are independent attention problems.
        if len(q)<=32768:return MHA._sdpa_attention(self,q,k,v,mask)
        assert len(mask)==len(q)
        outputs=[]
        for start in range(0,len(q),32768):
            ix=slice(start,start+32768)
            outputs.append(MHA._sdpa_attention(self,q[ix],k[ix],v[ix],mask[ix])[0])
        return torch.cat(outputs),None
    for layer in model.modules():
        if isinstance(layer,GroupSelfAttention):layer.forward=MethodType(attend,layer)
        if isinstance(layer,MHA):layer._sdpa_attention=MethodType(bounded_sdpa,layer)

@torch.inference_mode()
def main(shard,total,dev=False):
    torch.set_num_threads(2)
    pipe=Chronos2Pipeline.from_pretrained(str(ROOT/'weights'),device_map='cuda',torch_dtype=torch.bfloat16)
    pipe.model.eval()
    quantiles=pipe.model.chronos_config.quantiles
    columns=[quantiles.index(q) for q in (.05,.5,.95)]
    nchan=34
    def forecast(x,a,h):
        b=len(x)
        ctx=x.transpose(1,2).contiguous().reshape(b*nchan,48)
        future=x.new_full((b,nchan,16),float('nan'))
        future[:,9:11,:h]=a[:,:h,:2].transpose(1,2)
        group=torch.arange(b,device=x.device).repeat_interleave(nchan)
        q=pipe._predict_step(ctx,group,future.view(b*nchan,16),1)
        return q.reshape(b,nchan,len(quantiles),16)[:,:2,columns,h-1]
    panel0=panel('eicu')
    sx=torch.from_numpy(panel0[0][:2]).cuda();sa=torch.from_numpy(panel0[1][:2]).cuda()
    official=forecast(sx,sa,4)
    pack_groups(pipe.model,nchan)
    packed=forecast(sx,sa,4)
    maxdiff=(official-packed).abs().max().item()
    torch.testing.assert_close(official,packed,atol=.015,rtol=.015)
    changed=sa.clone();changed[:,4:]+=10
    torch.testing.assert_close(packed,forecast(sx,changed,4),rtol=0,atol=0)
    print('equivalence',maxdiff,flush=True)
    probe=[]
    for name in (('development',) if dev else ('reserved','eicu')):
        x,a,y,_,_=development() if dev else (panel(name) if name=='reserved' else panel0)
        ix=np.array_split(np.arange(len(x)),total)[shard]
        assert len(ix)
        x=torch.from_numpy(x[ix]).cuda();a=torch.from_numpy(a[ix]).cuda();y=y[ix]
        if not probe:
            for b in ((1024,2048,4096,6144,8192,10240) if dev else (32,64,128,256,512,768,1024)):
                if b>len(x):break
                try:
                    torch.cuda.reset_peak_memory_stats()
                    forecast(x[:b],a[:b],8);torch.cuda.synchronize();tic=time.monotonic()
                    forecast(x[:b],a[:b],8);torch.cuda.synchronize()
                    peak=torch.cuda.max_memory_allocated()
                    probe.append([b,b/(time.monotonic()-tic),peak])
                    print('probe',probe[-1],flush=True)
                    if peak>.77*torch.cuda.get_device_properties(0).total_memory:break
                except RuntimeError as error:
                    if not isinstance(error,torch.cuda.OutOfMemoryError) and 'invalid configuration' not in str(error) and 'canUse32BitIndexMath' not in str(error):raise
                    print('physical batch limit',b,str(error).splitlines()[0],flush=True)
                    torch.cuda.empty_cache();break
            fastest=max(v[1] for v in probe)
            batch=max(v[0] for v in probe if v[1]>=(.70 if dev else .86)*fastest and v[2]<torch.cuda.get_device_properties(0).total_memory*.88)
        pred=np.full((len(ix),8,2,3),np.nan,dtype=np.float32)
        for h in range(1,9):
            valid=np.flatnonzero(np.isfinite(y[:,h-1]).any(1))
            for start in range(0,len(valid),batch):
                ids=valid[start:start+batch]
                pred[ids,h-1]=forecast(x[ids],a[ids],h).float().cpu().numpy()
            print(name,h,len(valid),flush=True)
        assert np.isfinite(pred[...,1])[np.isfinite(y)].all()
        np.savez_compressed(ROOT/f'{name}_Chronos_{shard}.npz',idx=ix,pred=pred)
    tag='chronos_dev' if dev else 'chronos'
    (ROOT/f'{tag}_{shard}.json').write_text(json.dumps(dict(probes=probe,batch=batch,check=maxdiff,parameters=sum(p.numel() for p in pipe.model.parameters()))))
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),len(sys.argv)>3 and sys.argv[3]=='dev')
