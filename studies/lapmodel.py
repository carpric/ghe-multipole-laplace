import sys, numpy as np, time
from model.response import Circuit, MultiPipeResponse
from model.quadrature import nodes
import ref

def build(pe, angle=0.0):
    circ = Circuit.parallel_utubes([[0, 1]], [1.0])
    op = MultiPipeResponse([[-ref.xc, 0.0], [ref.xc, 0.0]], [ref.rp, ref.rp], [ref.beta, ref.beta],
                           ref.C, ref.lam, ref.gamma, pe, angle, circ)
    return op

def transfer(op, s):
    """H(s): s * Laplace transform of unit-step leg temperatures (= response to unit impulse transform)."""
    inc, _ = op.frequency(s)
    return op.right + inc

def step_euler(op, times, A=18.0, n=20, m=20):
    out = []
    for t in np.atleast_1d(times):
        s, w = nodes(t, A, n, m)
        s, w = s[0], w[0]
        acc = np.zeros(op.count)
        for sk, wk in zip(s, w):
            acc += (wk * transfer(op, sk) / sk).real
        out.append(acc)
    return np.array(out)

def step_talbot(op, times, N=24):
    # fixed Talbot contour (Abate-Valko)
    out = []
    for t in np.atleast_1d(times):
        r = 2*N/(5*t)
        acc = 0.5*np.exp(r*t)*(transfer(op, r)/r).real
        for k in range(1, N):
            th = k*np.pi/N
            cot = 1/np.tan(th)
            s = r*th*(cot+1j)
            sig = th + (th*cot-1)*cot
            acc = acc + (np.exp(t*s)*(transfer(op, s)/s)*(1+1j*sig)).real
        out.append(acc*r/N)
    return np.array(out)

if __name__ == "__main__":
    for pe in (0.0, ref.pe_of(0.1), ref.pe_of(1.0)):
        op = build(pe)
        t0 = time.time()
        ts = np.array([0.01, 0.1, 1, 10, 100, 1000])
        e = step_euler(op, ts); t1 = time.time()
        tb = step_talbot(op, ts); t2 = time.time()
        print(pe, op.right, t1-t0, t2-t1)
        print(np.c_[ts, e, tb, e-tb])
