import json, numpy as np, ref
OUT = './'
S = ref.H/ref.MCP*40     # K for 40 W/m
d = json.load(open('lap_fields.json'))
x = np.array(d['x']); y = np.array(d['y'])
X, Y = np.meshgrid(x, y)
for key in d:
    if key in ('x', 'y'): continue
    v = np.array(d[key])*S
    lines = ['x y T']
    for j in range(len(y)):
        for i in range(len(x)):
            t = v[j*len(x)+i]
            lines.append('%.3f %.3f %s' % (x[i], y[j], 'nan' if np.isnan(t) else '%.4f' % t))
        lines.append('')
    open(OUT+'field_%s.dat' % key.replace('.', 'p'), 'w').write('\n'.join(lines)+'\n')
    print(key, np.nanmax(v), np.nanmin(v))
