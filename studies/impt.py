import numpy as np, json
from lapmodel import build
from prod import tf
import ref
S = ref.H/ref.MCP
res = {}
for key, q in (('C0',0),('A',0.1),('B',1.0)):
    op = build(ref.pe_of(q))
    for P in (1, 6, 24, 168, 720, 8760):
        h = tf(op, 1j*2*np.pi*ref.T0S/(P*3600))
        f = h[:2].mean(); w = h[2]
        res[f'{key}_{P}'] = dict(absf=abs(f)*S, phf=-np.degrees(np.angle(f)), absw=abs(w)*S, phw=-np.degrees(np.angle(w)), absb=abs(f-w)*S, sup=[h[0].real,h[0].imag], ret=[h[1].real,h[1].imag], wall=[w.real,w.imag])
        print(key, P, {k: (round(v,4) if not isinstance(v,list) else v) for k,v in res[f'{key}_{P}'].items()})
json.dump(res, open('imp_table.json','w'), indent=1)
