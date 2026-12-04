import json
import numpy as np
import torch
from panels import panel
from run import ROOT,FINAL,GRU,TFT
from trajectory import M1,FourPath,WiderHead

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    nets={}
    for arm in ('M1','M2','TFT','GRU'):
        group=[]
        for seed in (1203,1204,1205):
            if arm in ('M1','M2'):
                net=M1() if arm=='M1' else FourPath()
                base=net if arm=='M1' else net.m1
                base.head=WiderHead(base.head)
                path=FINAL/f's1_f3_s{seed}_{arm}.pt'
            else:
                net=GRU() if arm=='GRU' else TFT()
                path=ROOT/f'{arm}_{seed}.pt'
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            group.append(net.eval().cuda())
        nets[arm]=group
    for name in ('eicu','reserved'):
        xx,aa,*_=panel(name)
        for arm,group in nets.items():
            if name=='reserved' and arm in ('GRU','TFT'):continue
            result=[]
            for start in range(0,len(xx),8192):
                x=torch.from_numpy(xx[start:start+8192]).cuda();a=torch.from_numpy(aa[start:start+8192,:,:2]).cuda()
                if arm in ('GRU','TFT'):
                    q=torch.stack([m(x.clamp(-15,15),a.contiguous().clamp(-15,15)) for m in group]).mean(0)
                else:
                    parts=[m(x,a) for m in group]
                    weight=torch.cat([z[0].exp()/len(group) for z in parts],1)[:,:,None,None]
                    mu=torch.cat([z[1] for z in parts],1);sd=torch.cat([z[2] for z in parts],1).sqrt()
                    mean=(weight*mu).sum(1)
                    bounds=[]
                    for quantile in [.05,.95]:
                        left=(mu-9*sd).amin(1);right=(mu+9*sd).amax(1)
                        for _ in range(18):
                            mid=(left+right)/2
                            less=(weight*torch.special.ndtr((mid[:,None]-mu)/sd)).sum(1)<quantile
                            left,right=torch.where(less,mid,left),torch.where(less,right,mid)
                        bounds.append((left+right)/2)
                    q=torch.stack([bounds[0],mean,bounds[1]],-1).transpose(1,2)
                result.append(q.cpu().numpy())
            np.savez_compressed(ROOT/f'{name}_{arm}.npz',pred=np.concatenate(result))
            print(name,arm,len(xx),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main()
