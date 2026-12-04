from pathlib import Path
import json
import numpy as np
from run import ROOT,FINAL

def panel(name):
    keys=('sx','sa','sy','sp','st')
    folder=FINAL/name
    files=sorted(folder.glob('part*.npz'))
    assert len(files)==json.loads((folder/'ready.json').read_text())['shards']
    columns={k:[] for k in keys}
    for f in files:
        with np.load(f) as z:
            if 'sx' in z:
                for k in keys:columns[k].append(z[k])
    return [np.concatenate(c) for c in columns.values()]
