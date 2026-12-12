"""Step response and harmonic transfer functions for the reference exchanger."""
import sys, json, time, numpy as np
from lapmodel import build
from model.quadrature import nodes
import ref
FLOWS = {'C0': 0.0, 'A': 0.1, 'B': 1.0}   # Darcy flux, m/day

def tf(op, s):
    inc, st = op.frequency(s, True)
    return np.r_[op.right + inc, st[3][len(op.m)//2]]   # sup, ret, mean wall

def talbot(op, t, N=24):
    r = 2*N/(5*t)
    acc = 0.5*np.exp(r*t)*(tf(op, r)/r).real
    for k in range(1, N):
        th = k*np.pi/N; cot = 1/np.tan(th)
        s = r*th*(cot+1j); sig = th + (th*cot-1)*cot
        acc = acc + (np.exp(t*s)*(tf(op, s)/s)*(1+1j*sig)).real
    return acc*r/N

def euler(op, t):
    s, w = nodes(t); s, w = s[0], w[0]
    return sum((wk*tf(op, sk)/sk).real for sk, wk in zip(s, w))

if __name__ == "__main__":
    which = sys.argv[1]
    out = {}
    for key, q in FLOWS.items():
        op = build(ref.pe_of(q))
        if which == 'step':
            ts = np.geomspace(1e-3, 2e4, 71)
            t0 = time.time()
            vals = np.array([talbot(op, t) for t in ts])
            chk = np.array([euler(op, t) for t in ts[::10]])
            out[key] = dict(tau=ts.tolist(), val=vals.tolist(), euler_tau=ts[::10].tolist(), euler=chk.tolist(), sec=time.time()-t0)
            print(key, time.time()-t0, np.max(np.abs(vals[::10]-chk)), flush=True)
        elif which == 'freq':
            P = np.geomspace(600, 2*365*86400, 91)            # periods in seconds
            w = 2*np.pi*ref.T0S/P
            vals = np.array([tf(op, 1j*x) for x in w])
            out[key] = dict(period_s=P.tolist(), re=vals.real.tolist(), im=vals.imag.tolist())
            print(key, 'done', flush=True)
    json.dump(out, open(f'lap_{which}.json', 'w'))
