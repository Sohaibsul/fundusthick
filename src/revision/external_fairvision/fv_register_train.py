"""FairVision feasibility (Training split only): register the OCT en-face projection into the SLO image (NCC template matching over
box size and position) for 300 random Training files; output the box and NCC per file for choosing the crop rule and quality threshold."""
import os, numpy as np, cv2, pandas as pd, random
from scipy.ndimage import gaussian_filter
D = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/fairvision_dr/Training'
def norm(x): x = x.astype(np.float32); x = x - gaussian_filter(x, 6); return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)
fs = sorted(f for f in os.listdir(D) if f.endswith('.npz')); random.seed(1); fs = sorted(random.sample(fs, 300)); rows = []
for f in fs:
    z = np.load(os.path.join(D, f)); s = norm(z['slo_fundus']); e = norm(z['oct_bscans'].astype(np.float32).mean(1)); best = (-1,)
    for sx in range(90, 141, 4):
        for sy in range(110, 171, 4):
            r = cv2.matchTemplate(s, cv2.resize(e, (sx, sy), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best[0]: best = (mx, sx, sy, loc[0], loc[1])
    rows.append(dict(file=f, ncc=best[0], w=best[1], h=best[2], x=best[3], y=best[4], slo_mean=float(z['slo_fundus'].mean()), slo_std=float(z['slo_fundus'].std())))
d = pd.DataFrame(rows); d.to_csv('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/fairvision/train_registration.csv', index=False)
print(d.describe().round(2).to_string())
for t in (0.10, 0.15, 0.20): print('NCC >=', t, (d.ncc >= t).mean().round(3), 'box median among them', d[d.ncc >= t][['w', 'h', 'x', 'y']].median().to_dict(), 'IQR x', d[d.ncc >= t].x.quantile([.25, .75]).tolist(), 'y', d[d.ncc >= t].y.quantile([.25, .75]).tolist())
