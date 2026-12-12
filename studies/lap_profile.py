import json, numpy as np
from lapmodel import build
import ref
N = 24
k = np.arange(N); th = k*np.pi/N
z = np.empty(N, complex); w = np.empty(N, complex)
z[0] = 2*N/5; w[0] = 0.5*(2/5)*np.exp(z[0])/z[0]
cot = 1/np.tan(th[1:]); z[1:] = (2*N/5)*th[1:]*(cot+1j); sig = th[1:]+(th[1:]*cot-1)*cot
w[1:] = (2/5)*np.exp(z[1:])*(1+1j*sig)/z[1:]
ang = np.linspace(-180, 180, 145)
P = np.column_stack((np.cos(np.radians(ang)), np.sin(np.radians(ang))))
out = {'angle': ang.tolist()}
for key, q in {'C0': 0.0, 'B': 1.0}.items():
    op = build(ref.pe_of(q)); op.poles, op.weights = z, w
    for t in (1.0, 16.0, 100.0):
        out[f'{key}_{t:g}'] = np.real(op.fields(t, P)).tolist()
        print(key, t, np.mean(out[f'{key}_{t:g}']), flush=True)
json.dump(out, open('lap_profile.json', 'w'))
