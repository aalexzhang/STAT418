import numpy as np, pandas as pd
from main import load_model, load_cube, predict_proba

clf, cube = load_model(), load_cube()
lat, w0 = cube.lat.values, np.cos(np.radians(cube.lat.values))

def suit(period, m, hold=()):
    d = {f: cube[f].sel(period='present' if f in hold else period, month=m).values
         for f in cube.attrs['feature_order']}
    return predict_proba(clf, pd.DataFrame(d))

center = lambda s: (s * w0 * lat).sum() / (s * w0).sum()

for period in ('2041-2060', '2081-2100'):
    print(period, '| all inputs: change, shift | salinity held at present: change, shift')
    for m in range(1, 13):
        p = suit('present', m)
        a, b = suit(period, m), suit(period, m, hold=('sal',))
        print(f"{m:2d} | {np.average(a-p, weights=w0):+.3f} {center(a)-center(p):+.2f}° "
              f"| {np.average(b-p, weights=w0):+.3f} {center(b)-center(p):+.2f}°")