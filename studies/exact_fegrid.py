import json, numpy as np
from lapmodel import build
from prod import talbot, tf, FLOWS
import ref
taus = (np.arange(10000)+1)*0.01
taus = taus[9::10]
idx = np.unique(np.round(np.geomspace(1, 1000, 90)).astype(int)) - 1
taus = taus[idx]
out = {}
for key, q in FLOWS.items():
    op = build(ref.pe_of(q))
    v = np.array([talbot(op, t) for t in taus])
    w = 2*np.pi*ref.T0S/86400
    h = tf(op, 1j*w)
    out[key] = dict(tau=taus.tolist(), val=v.tolist(), per=[[z.real, z.imag] for z in h])
    print(key, flush=True)
json.dump(out, open('exact_fegrid.json', 'w'))
