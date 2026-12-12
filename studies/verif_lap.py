"""Compare the physical FE histories with the multipoles at the same times."""
import csv
import json
import numpy as np

import ref
S = ref.H/ref.MCP                     # m K/W per normalized unit
OUT = './'
fe = json.load(open('fe_lap.json')); ex = json.load(open('exact_fegrid.json'))
P = 86400/ref.T0S; dtp = P/256; w = 2*np.pi/P; dl = dtp/2
# Instantaneous response of the equal-pipe circuit with zero wall rise.
D = {'sup': 0.5/ref.psi + 0.5, 'ret': 0.5/ref.psi - 0.5}
rows = []; summ = {}
for key in ('C0', 'A', 'B'):
    e = np.array(ex[key]['val']); tau = np.array(ex[key]['tau'])
    em, ew = e[:, :2].mean(1), e[:, 2]
    def g(m):
        f = fe[f'{key}_{m}']
        return np.array(f['tau']), (np.array(f['sup'])+np.array(f['ret']))/2, np.array(f['wall'])
    t3, m3, w3 = g('M3'); t2, m2, w2 = g('M2')
    ii = np.array([int(np.argmin(np.abs(t3-x))) for x in tau]); assert np.allclose(t3[ii], tau)
    m3f, w3f = m3, w3; t3f = t3
    t3, m3, w3, m2, w2 = t3[ii], m3[ii], w3[ii], m2[ii], w2[ii]
    dm, dw = (m3-em)*S, (w3-ew)*S
    sel = tau >= 0.1 - 1e-12
    dmm = np.max(np.abs(dm[sel])); dwm = np.max(np.abs(dw[sel]))
    rel = np.max(np.abs(m3-em)[sel]/em[sel])
    d23 = np.max(np.abs(m3-m2)[sel])*S; d23w = np.max(np.abs(w3-w2)[sel])*S
    # periodic
    pf = fe[f'{key}_M3']['periodic']
    Hfe = {k: complex(*pf[k]) for k in pf}
    for k in ('sup', 'ret'):
        Hfe[k] = Hfe[k] - D[k]*(np.exp(-1j*w*dl)-1)
    hl = ex[key]['per']; Hl = dict(sup=complex(*hl[0]), ret=complex(*hl[1]), wall=complex(*hl[2]))
    Hm_fe = (Hfe['sup']+Hfe['ret'])/2; Hm = (Hl['sup']+Hl['ret'])/2
    da = abs(Hm_fe)/abs(Hm)-1; dph = np.degrees(np.angle(Hm_fe)-np.angle(Hm))
    daw = abs(Hfe['wall'])/abs(Hl['wall'])-1; dphw = np.degrees(np.angle(Hfe['wall'])-np.angle(Hl['wall']))
    summ[key] = dict(dmm=dmm, dwm=dwm, rel=rel, d23=d23, d23w=d23w, da=da, dph=dph, daw=daw, dphw=dphw, nodes=fe[f'{key}_M3']['nodes'], sec=fe[f'{key}_M3']['sec'])
    # Each step interval includes the observation at tau = 1.
    early = sel & (tau <= 1)
    later = tau >= 1
    rows.append([key, np.max(abs(dm[early])), np.max(abs(dm[later])), dwm,
                 np.max(abs(m3[later]-m2[later]))*S, 100*abs(da), abs(dph)])
    print(key, summ[key])
    # FE marks for figure
    pick = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    idx = [int(np.argmin(np.abs(t3f-p))) for p in pick]
    f = fe[f'{key}_M3']
    arr = np.column_stack((t3f[idx]*ref.T0S/3600, np.array(f['sup'])[idx]*S, np.array(f['ret'])[idx]*S, m3f[idx]*S, w3f[idx]*S))
    np.savetxt(OUT+f'fe_step_{key}.dat', arr, header='hours sup ret mean wall', comments='', fmt='%.6g')
json.dump(summ, open('verif_summary.json', 'w'), indent=1)
with open("response-errors.csv", "w", newline="") as file:
    out = csv.writer(file, lineterminator="\n")
    out.writerow(["case", "fluid_tau_0.1_1", "fluid_tau_1_100", "wall_tau_0.1_100",
                  "fluid_refinement_tau_1_100", "daily_amplitude_pct", "daily_phase_deg"])
    out.writerows(rows)
