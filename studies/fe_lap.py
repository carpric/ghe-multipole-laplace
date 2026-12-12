import sys, json, time, numpy as np
from fem import FiniteElements
import ref
CHI = ref.C/(2*np.pi*ref.lam)
PIPES = [(-ref.xc, 0, ref.rp), (ref.xc, 0, ref.rp)]
MESH = {'M1': dict(spacing=.048, nwall=96, nr=96), 'M2': dict(spacing=.034, nwall=128, nr=128), 'M3': dict(spacing=.024, nwall=192, nr=192)}
out = {}
for key, q in {'C0': 0.0, 'A': 0.1, 'B': 1.0}.items():
    pe = ref.pe_of(q)
    for m, kw in MESH.items():
        fe = FiniteElements(PIPES, ref.lam, 1/ref.gamma, [ref.beta, ref.beta], CHI, outer=60., **kw)
        t0 = time.time()
        dt = 0.01; n = 10000
        r = fe.run(dt, np.ones(n), np.tile([pe, 0], (n, 1)))
        step = dict(tau=((np.arange(n)+1)*dt)[9::10].tolist(), sup=(r[9::10,1]/CHI).tolist(), ret=(r[9::10,2]/CHI).tolist(), wall=(r[9::10,3]/CHI).tolist(), nodes=fe.nodes, sec=time.time()-t0)
        # periodic: one-day period
        P = 86400/ref.T0S; dtp = P/256; npr = 256*12
        fe2 = FiniteElements(PIPES, ref.lam, 1/ref.gamma, [ref.beta, ref.beta], CHI, outer=80., **kw)
        tm = (np.arange(npr)+0.5)*dtp
        r2 = fe2.run(dtp, np.sin(2*np.pi*tm/P), np.tile([pe, 0], (npr, 1)))
        te = (np.arange(npr)+1)*dtp
        last = slice(npr-256, npr)
        res = {}
        for j, name in ((1, 'sup'), (2, 'ret'), (3, 'wall')):
            y = r2[last, j]/CHI; t = te[last]
            A = np.column_stack((np.sin(2*np.pi*t/P), np.cos(2*np.pi*t/P), np.ones_like(t)))
            c = np.linalg.lstsq(A, y, rcond=None)[0]
            res[name] = complex(c[0], c[1])   # y = Re(H) sin + Im(H) cos  -> H = c0 + i c1
        step['periodic'] = {k: [v.real, v.imag] for k, v in res.items()}
        out[f'{key}_{m}'] = step
        print(key, m, fe.nodes, round(time.time()-t0, 1), res, flush=True)
json.dump(out, open('fe_lap.json', 'w'))
