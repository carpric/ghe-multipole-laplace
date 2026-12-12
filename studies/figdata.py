"""Export dimensional temperature histories and impedances."""
import csv
import json

import numpy as np

from prod import FLOWS
import ref
OUT = './'
S = ref.H/ref.MCP                 # K per W/m, per unit normalized temperature
def save(name, header, cols):
    np.savetxt(OUT+name, np.column_stack(cols), header=header, comments='', fmt='%.6g')

step = json.load(open('lap_step.json'))
freq = json.load(open('lap_freq.json'))
direct = json.load(open("imp_table.json"))
with open("periodic.csv", newline="") as f:
    daily, peak = csv.DictReader(f)
summary = {
    "daily_increase_percent_B": float(daily["increase_pct"]),
    "refined_peak_B": {"period_h": float(peak["period_h"]),
                       "increase_percent": float(peak["increase_pct"])},
}
# The Euler check uses every tenth time in the Talbot series.
with open("contours.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["darcy_m_day", "tau", "Talbot_supply", "Talbot_return", "Talbot_wall",
                  "Euler_supply", "Euler_return", "Euler_wall", "max_abs"])
    for k, d in step.items():
        np.testing.assert_array_equal(d["tau"][::10], d["euler_tau"])
        for t, a, b in zip(d["euler_tau"], d["val"][::10], d["euler"], strict=True):
            out.writerow([FLOWS[k], t, *a, *b, max(abs(np.subtract(a, b)))])

# --- step responses, m K/W, time in hours
for k, d in step.items():
    t = np.array(d['tau']); v = np.array(d['val'])
    save(f'step_{k}.dat', 'hours sup ret mean wall bore', [t*ref.T0S/3600, v[:, 0]*S, v[:, 1]*S, v[:, :2].mean(1)*S, v[:, 2]*S, (v[:, :2].mean(1)-v[:, 2])*S])
# The plot uses the sweep. The tabulated periods use direct complex solves.
amplitude = {}
for k, d in freq.items():
    P = np.array(d['period_s']); H = np.array(d['re'])+1j*np.array(d['im'])
    Fm = H[:, :2].mean(1); W = H[:, 2]
    amplitude[k] = abs(Fm)*S
    save(f'imp_{k}.dat', 'hours absf argf absw argw absb', [P/3600, abs(Fm)*S, -np.degrees(np.angle(Fm)), abs(W)*S, -np.degrees(np.angle(W)), abs(Fm-W)*S])
    summary[k] = {p: direct[f"{k}_{p}"]["absf"] for p in (1, 24, 168, 720, 8760)}
# cut-off periods
for name, q in (('A', 0.1), ('B', 1.0)):
    vT = ref.CW*q/86400/ref.CS
    summary['Pc_hours_'+name] = 8*np.pi*ref.AS/vT**2/3600
    periods = np.array(freq[name]["period_s"])
    np.testing.assert_array_equal(periods, freq["C0"]["period_s"])
    change = 100*(amplitude[name]/amplitude["C0"]-1)
    j = change.argmax()
    summary["sweep_"+name] = {
        "sampled_peak_increase_percent": float(change[j]),
        "sampled_peak_period_h": float(periods[j]/3600),
        "direct_change_percent": {
            p: 100*(value/summary["C0"][p]-1) for p, value in summary[name].items()
        }
    }
json.dump(summary, open('summary_freq.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
