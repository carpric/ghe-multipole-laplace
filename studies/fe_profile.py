import json, time, numpy as np
from fem import FiniteElements
import ref
CHI = ref.C/(2*np.pi*ref.lam)
PIPES = [(-ref.xc, 0, ref.rp), (ref.xc, 0, ref.rp)]
nw = 192
fe = FiniteElements(PIPES, ref.lam, 1/ref.gamma, [ref.beta, ref.beta], CHI, outer=60., spacing=.024, nwall=nw, nr=192)
xy = fe.coordinates[:nw]; ang = np.degrees(np.arctan2(xy[:,1], xy[:,0]))
pe = ref.pe_of(1.0); dt = 0.01
lu = None
k = fe.base + pe*fe.advection[0]
from scipy.sparse.linalg import splu
lu = splu((fe.mass/dt + .5*k).tocsc()); rhs = (fe.mass/dt - .5*k).tocsr()
state = np.zeros(fe.free); out = {'angle': ang.tolist(), 'nodes': fe.nodes}
targets = {100: '1', 1600: '16', 10000: '100'}
t0=time.time()
for i in range(1, 10001):
    state = lu.solve(rhs @ state + fe.force)
    if i in targets:
        out[targets[i]] = (state[:nw]/CHI).tolist(); print(i, time.time()-t0, flush=True)
json.dump(out, open('fe_profile.json','w'))
