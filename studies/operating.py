import json, numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
import ref
OUT = './'
S = ref.H/ref.MCP
step = json.load(open('lap_step.json'))
dt_h = 0.25; days = 28
n = int(days*24/dt_h)
th = (np.arange(n)+1)*dt_h
tau = th*3600/ref.T0S
# load: 60 W/m from 08:00 to 20:00, zero otherwise (heat injection, cooling-dominated building)
hour = (np.arange(n)*dt_h) % 24
q = np.where((hour >= 8) & (hour < 20), 60.0, 0.0)
dq = np.diff(np.r_[0.0, q])
res = {}
cols = [th/24]
for k, d in step.items():
    t = np.array(d['tau']); v = np.array(d['val'])
    m = v[:, :2].mean(1)
    sp = CubicSpline(np.log(t), m)
    G = sp(np.log(tau))*S          # K per W/m
    y = fftconvolve(dq, G)[:n]
    cols.append(10 + y)
    last = slice(n-int(24/dt_h), n)
    # End-of-interval samples immediately before the change in load.
    i, j = [int((27*24+h)/dt_h)-1 for h in (8, 20)]
    res[k] = dict(day28_before_injection=float(10+y[i]), day28_end_injection=float(10+y[j]),
                  endpoint_swing_K=float(y[j]-y[i]), day28_max=float(10+y[last].max()), day28_min=float(10+y[last].min()), swing=float(y[last].max()-y[last].min()),
                  day7_max=float(10+y[int(6*24/dt_h):int(7*24/dt_h)].max()))
cols.append(q)
np.savetxt(OUT+'operating.dat', np.column_stack(cols)[::2], header='day C0 A B q', comments='', fmt='%.5g')
json.dump(res, open('summary_operating.json', 'w'), indent=1); print(json.dumps(res, indent=1))
