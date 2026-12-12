import numpy as np, ref
from steadyfactor import factor
from scipy.special import i0, k0
from lapmodel import build
from prod import tf
OUT = './'
pe = np.r_[np.linspace(0.05, 1, 20), np.linspace(1.25, 10, 36)]
rows = []
for p in pe:
    f0, fl, f1, fi = factor(p, 1e-6), factor(p, ref.lam), factor(p, 1.0), factor(p, 1e6)
    v = 1 + 0.368*p - 6.11e-3*p**2
    rows.append((p, f0, fl, f1, fi, v, 100*(v/fl-1), 100*(v/f1-1)))
np.savetxt(OUT+'steady_factor.dat', rows, header='pe uniform lamref lam1 isothermal vdv devref dev1', comments='', fmt='%.6g')
# The graphical interpolation uses the coordinates as exported for plotting.
curve_pe, curve_f = np.loadtxt('steady_factor.dat', skiprows=1, usecols=(0, 2), unpack=True)
S = ref.H/ref.MCP
ut = []
bearings = []
angles = (0, 45, 90, 180)
for q in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0):
    p = ref.pe_of(q); op = build(p); v = tf(op, 1e-10)
    zw = v[2].real*S; zf = (v[0]+v[1]).real/2*S
    mils = i0(p/2)*k0(p/2)/(2*np.pi*ref.KS)
    concentric = np.interp(float(f'{p:.6g}'), curve_pe, curve_f)
    ut.append((p, q, zw/mils, zw, zf, zf-zw, mils, concentric))
    # Evaluate the centered-source factor at the exact Pe for each angular comparison.
    fc = factor(p, ref.lam)
    row = [p, fc]
    for angle in angles:
        response = v if angle == 0 else tf(build(p, np.deg2rad(angle)), 1e-10)
        wall = response[2].real*S
        ratio = wall/mils
        row.extend([wall, ratio, 100*(ratio/fc-1)])
    bearings.append(row)
    print(q, p, zw/mils, zw, zf, flush=True)
np.savetxt(OUT+'steady_utube.dat', ut, header='pe darcy ratio zw zf zb mils fconc', comments='', fmt='%.6g')
columns = [f'{key}{angle}' for angle in angles for key in ('zw', 'f', 'dev')]
np.savetxt('bearings.dat', bearings, header='pe fc '+' '.join(columns), comments='', fmt='%.11g')
