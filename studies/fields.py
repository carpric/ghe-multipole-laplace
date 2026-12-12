import json, time, numpy as np
from lapmodel import build
import ref
N = 24
k = np.arange(N); th = k*np.pi/N
z = np.empty(N, complex); w = np.empty(N, complex)
z[0] = 2*N/5; w[0] = 0.5*(2/5)*np.exp(z[0])/z[0]
cot = 1/np.tan(th[1:]); z[1:] = (2*N/5)*th[1:]*(cot+1j); sig = th[1:]+(th[1:]*cot-1)*cot
w[1:] = (2/5)*np.exp(z[1:])*(1+1j*sig)/z[1:]
xs = np.linspace(-3, 7, 101); ys = np.linspace(-3, 3, 61)
X, Y = np.meshgrid(xs, ys); P = np.column_stack((X.ravel(), Y.ravel()))
inside = np.zeros(len(P), bool)
for cx in (-ref.xc, ref.xc):
    inside |= np.hypot(P[:, 0]-cx, P[:, 1]) < ref.rp + 1e-9
out = {'x': xs.tolist(), 'y': ys.tolist()}
for key, q in {'C0': 0.0, 'A': 0.1, 'B': 1.0}.items():
    op = build(ref.pe_of(q)); op.poles, op.weights = z, w
    for t in (1.0, 16.0, 100.0):
        t0 = time.time()
        v = np.full(len(P), np.nan)
        v[~inside] = op.fields(t, P[~inside])
        out[f'{key}_{t:g}'] = v.tolist()
        print(key, t, time.time()-t0, np.nanmax(v), flush=True)
json.dump(out, open('lap_fields.json', 'w'))
