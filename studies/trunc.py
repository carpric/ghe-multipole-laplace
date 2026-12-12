import numpy as np, json
from lapmodel import build
from model.boundary import Exterior
from prod import talbot, tf
import ref
out = {}
for key, q in (('A', 0.1), ('B', 1.0)):
    pe = ref.pe_of(q)
    base = build(pe)
    hi = build(pe); hi.n = np.arange(-18, 19); hi.m = np.arange(-33, 34); hi.exterior = Exterior(pe, hi.m, 56, 21)
    ts = [0.05, 1, 16, 100, 1000]
    a = np.array([talbot(base, t) for t in ts]); b = np.array([talbot(hi, t) for t in ts])
    w = [2*np.pi*ref.T0S/P for P in (3600, 86400, 30*86400)]
    fa = np.array([tf(base, 1j*x) for x in w]); fb = np.array([tf(hi, 1j*x) for x in w])
    out[key] = dict(step=float(np.max(np.abs(a-b))), freq=float(np.max(np.abs(fa-fb))), stepval=a.tolist())
    print(key, out[key], flush=True)
json.dump(out, open('trunc.json', 'w'))
