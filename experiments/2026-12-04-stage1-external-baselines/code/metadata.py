import json
from pathlib import Path
from run import ROOT
def main():
    rows={}
    for arm in ('GRU','TFT'):
        for f in sorted(ROOT.glob('*'+arm+'_*.json')):
            rows[f.stem]=json.loads(f.read_text())
    chronos={f.stem:json.loads(f.read_text()) for f in sorted(ROOT.glob('chronos_*.json'))}
    cv={}
    for f in sorted(ROOT.glob('cv_*.log')):
        lines=f.read_text().splitlines()
        measured=[list(map(int,s.split(','))) for s in lines if s[:1].isdigit() and ',' in s]
        cv[f.stem]=dict(start=lines[0],max_used_MiB=max(v[0] for v in measured),max_utilization=max(v[1] for v in measured))
    (ROOT/'run_metadata.json').write_text(json.dumps(dict(full_and_oof_fits=rows,chronos=chronos,card_samples=cv),indent=2))
if __name__=='__main__':main()
