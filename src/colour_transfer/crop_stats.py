"""Control for A31 item 1: 8 plain statistics of the same IR-like macular crop (no OCT learning). usage: crop_stats.py out.csv dirs..."""
import sys, glob, os, numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
def st(p):
    a = np.asarray(Image.open(p).convert('RGB')); m = a[..., 0] > 15; ys, xs = np.nonzero(m)
    if len(ys) < 100: ys, xs = np.array([0, a.shape[0] - 1]), np.array([0, a.shape[1] - 1])
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; d = max(ys.max() - ys.min(), xs.max() - xs.min()); h = int(d / 3)
    g = np.pad(a[..., 1], h)[int(cy):int(cy) + 2 * h, int(cx):int(cx) + 2 * h].astype(np.float32); c = g[h // 2:3 * h // 2, h // 2:3 * h // 2]
    q = np.percentile(g, [5, 50, 95]); return [os.path.basename(p), g.mean(), g.std(), *q, c.mean(), c.std(), np.abs(np.diff(g, axis=1)).mean()]
fs = sorted(p for d in sys.argv[2:] for p in glob.glob(os.path.join(d, '*.jp*g')))
with ProcessPoolExecutor(8) as ex: rows = list(ex.map(st, fs, chunksize=32))
pd.DataFrame(rows, columns=['filename', 'cs_mean', 'cs_std', 'cs_p5', 'cs_p50', 'cs_p95', 'cs_cmean', 'cs_cstd', 'cs_grad']).to_csv(sys.argv[1], index=False); print(len(rows))
