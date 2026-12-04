import json
import sys
import warnings
from pathlib import Path
import numpy as np
from panels import panel
from run import ROOT,FINAL
from benchmark1 import summarize
warnings.filterwarnings('ignore',message='Mean of empty slice')

SEEDS=(1203,1204,1205)
SCALE=np.array([20.,15.])

def collapse(episode,p):
    valid=np.isfinite(episode)
    if not valid.any():return []
    _,inv,count=np.unique(p[valid],return_inverse=True,return_counts=True)
    return np.bincount(inv,weights=episode[valid])/count

def paired(episode,p):
    v=collapse(episode,p)
    if not len(v):return None
    rng=np.random.default_rng(1203)
    samples=[v[rng.integers(len(v),size=len(v))].mean() for _ in range(2000)]
    return dict(delta=float(v.mean()),ci=np.quantile(samples,[.025,.975]).tolist(),patients=len(v))

def evaluate(name):
    x,a,y,p,t=panel(name)
    assert (t<3).all()
    y=y*SCALE
    arms={}
    held={}
    for arm in ('M1','M2','GRU','TFT'):
        if arm in ('GRU','TFT') and name=='reserved':
            zs=[np.load(ROOT/f'{arm}_{s}.npz') for s in SEEDS]
            arms[arm]=np.mean([z['pred'] for z in zs],0)
            held[arm]=np.mean([z['hold'] for z in zs],0)
            for z in zs:z.close()
        else:arms[arm]=np.load(ROOT/f'{name}_{arm}.npz')['pred']
    cs=[np.load(ROOT/f'{name}_Chronos_{s}.npz') for s in range(6)]
    assert np.array_equal(np.concatenate([c['idx'] for c in cs]),np.arange(len(y)))
    arms['Chronos2']=np.concatenate([c['pred'] for c in cs])
    for c in cs:c.close()
    last=np.where(x[:,-1,[13,17]]>0,x[:,-1,:2],np.nan)
    arms['LOCF']=np.full_like(arms['M1'],np.nan)
    arms['LOCF'][...,1]=last[:,None,:]
    out={'total_patients':len(np.unique(p)),'total_episodes':len(p),'arms':{},'groups':{}}
    late={};errors={}
    for arm,raw in arms.items():
        v=raw*SCALE[None,None,:,None]
        pred=v[...,1];lo=v[...,0];hi=v[...,2]
        if arm!='LOCF':
            assert np.isfinite(v).all(-1)[np.isfinite(y)].all(),arm
        late[arm]=np.nanmean(np.abs(pred-y)[:,3:],1)
        errors[arm]=np.abs(pred-y)
        schema=v[...,[1,0,2]].transpose(0,3,2,1)
        stats=summarize(schema,y.transpose(0,2,1),p,t)
        valid=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)
        crossings=(lo>pred)|(pred>hi)
        details=out['arms'][arm]={'by_time':stats,'crossed_points_fraction':float(crossings[valid].mean()) if valid.any() else None}
        if valid.any():
            cov=np.where(valid,(lo<=y)&(y<=hi),np.nan)
            for key,vals in [('coverage90',cov),('width90',np.where(valid,hi-lo,np.nan))]:
                details[key+'_late_MAP']=float(np.mean(collapse(np.nanmean(vals[:,3:,1],1),p)))
        if arm in held:
            err_hold=np.nanmean(abs(held[arm][...,1]*SCALE-y)[:,3:,1],1)
            details['actual_minus_constant_MAP']=paired(late[arm][:,1]-err_hold,p)
    for typ,mask in [('all',t<3),('increase',t==0),('decrease',t==1),('stop',t==2)]:
        groups=out['groups'][typ]={}
        for arm,loss in late.items():
            vals={}
            groups[arm]=vals
            for j,k in enumerate(['HR','MAP']):
                v=loss[mask,j]
                pat=collapse(v,p[mask])
                vals[k]=dict(mae=float(pat.mean()),patients=len(pat),episodes=int(np.isfinite(v).sum()),delta_vs_M2=paired(v-late['M2'][mask,j],p[mask]))
    original=json.loads((FINAL/'final_scorecard.json').read_text())
    key='external_eICU' if name=='eicu' else 'MIMIC_reserved_reanalysis'
    for typ,z in out['groups'].items():
        v=z['M2']['MAP']
        expected=original[key]['Stage1']['absolute'][typ]['final_MAP_MAE_patients_episodes']
        assert np.allclose([v['mae'],v['patients'],v['episodes']],expected,atol=2e-4,rtol=0),(name,typ,v,expected)
    return out

def oof():
    y=[];p=[];keep=[];last=[]
    for f in sorted((FINAL.parent/'m1-two-stage.6SCqroTu/private_all').glob('shard_*.npz')):
        with np.load(f) as z,np.load(FINAL.parent/'m1-gru96.GGYSHJFU/private_all'/f.name) as new:
            y.append(z['fy']);p.append(z['ep']);keep.append((z['eg']==0)&(z['typ']!=3))
            x=new['pre'][:,-1];last.append(np.where(x[:,[13,17]]>0,x[:,:2],np.nan))
    y=np.concatenate(y)*SCALE;p=np.concatenate(p)
    losses={};out={}
    for arm in ('M2','M1','GRU','TFT','Chronos2','LOCF'):
        vals=[]
        for s in ((None,) if arm in ('Chronos2','LOCF') else SEEDS):
            if arm in ('Chronos2','LOCF'):
                ids=np.flatnonzero(np.concatenate(keep))
                if arm=='Chronos2':
                    parts=[np.load(ROOT/f'development_Chronos_{i}.npz') for i in range(3)]
                    assert np.array_equal(np.concatenate([v['idx'] for v in parts]),np.arange(len(ids)))
                    q=np.concatenate([v['pred'][...,1] for v in parts])
                    for v in parts:v.close()
                    assert np.isfinite(q)[np.isfinite(y[ids])].all()
                else:q=np.concatenate(last)[ids,None,:]
                err=np.abs(q*SCALE-y[ids])
            elif arm in ('GRU','TFT'):
                parts=[np.load(ROOT/f'oof_{arm}_{s}_{f}.npz') for f in range(3)]
                ids=np.concatenate([v['idx'] for v in parts]);q=np.concatenate([v['pred'][...,1] for v in parts])
                err=np.abs(q*SCALE-y[ids])
                for v in parts:v.close()
            else:
                with np.load(FINAL/f'bench_{arm}_{s}.npz') as z:ids=z['ix'];err=z['err'].transpose(0,2,1)
            order=np.argsort(ids);ids=ids[order];err=err[order]
            if arm=='M2' and not vals:common=ids
            assert np.array_equal(ids,common) and len(np.unique(ids))==len(ids)
            vals.append(err)
        losses[arm]=np.nanmean(np.mean(vals,axis=0)[:,3:],axis=1)
        out[arm]={}
        for j,k in enumerate(['HR','MAP']):
            error=losses[arm][:,j];rows=collapse(error,p[common])
            out[arm][k]=dict(mae=float(rows.mean()),episodes=int(np.isfinite(error).sum()),patients=len(rows),delta_vs_M2=paired(error-losses['M2'][:,j],p[common]))
    return out

if __name__=='__main__':
    if sys.argv[1]=='oof': result={'oof':oof()}
    else:result={name:evaluate(name) for name in ('reserved','eicu')}
    (ROOT/(sys.argv[1]+'_scores.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
