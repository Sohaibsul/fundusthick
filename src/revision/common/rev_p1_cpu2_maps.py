"""Map metrics of rev_p1_cpu2.py (same functions), for any target set. Visits with >= 500 valid target cells."""
import os, numpy as np
from scipy.ndimage import gaussian_filter
def ssim(a, b, sigma=1.5):
    c1, c2 = 0.01 ** 2, 0.03 ** 2; f = lambda x: gaussian_filter(x, sigma); ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))
G = 56; yy, xx = np.mgrid[0:G, 0:G]
def geom(t):
    ok = np.isfinite(t); ys, xs = np.where(ok); mm = 6.0 / (xs.max() - xs.min() + 1); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    return ok, np.hypot(yy - cy, xx - cx) * mm, (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
def map_row(m, t):
    ok, rad, sl = geom(t); e = np.abs(m - t); a = np.clip((np.where(ok, t, m) - 150) / 450, 0, 1); b = np.clip((m - 150) / 450, 0, 1)
    mse = np.mean(((a - b)[ok]) ** 2)
    return [np.sqrt(np.mean(((m - t)[ok]) ** 2)), e[ok].mean(), ssim(a[sl], b[sl]), 10 * np.log10(1 / max(mse, 1e-12)),
            e[ok & (rad <= 0.5)].mean(), e[ok & (rad > 0.5) & (rad <= 1.5)].mean(), e[ok & (rad > 1.5) & (rad <= 3.0)].mean()]
def map_table(SET, E, TT, M):
    T, R2I = E.T, E.R2I; MU = {}
    for t in sorted(set(sum(M.values(), []))):
        mu = {}
        for k in range(5):
            z = np.load(os.path.join(E.RD, f'{t}_fold{k}.npz'), allow_pickle=True); rr, mm = z['test_rid'], z['test_mu']
            for i, r in enumerate(rr): mu[r] = mm[i].astype(np.float32)
        MU[t] = mu
    rids = sorted(r for r in set.intersection(*[set(m) for m in MU.values()]) if np.isfinite(TT[R2I[r]]).sum() >= 500)
    fold = np.array([T['fold'][R2I[r]] for r in rids])
    allr = [r for r in T['rid'] if np.isfinite(TT[R2I[r]]).sum() >= 500]; af = np.array([T['fold'][R2I[r]] for r in allr])
    mm = {k: np.nanmean(np.stack([TT[R2I[r]].astype(np.float32) for r, f in zip(allr, af) if f != k]), 0) for k in range(5)}
    rows = {'Mean training map': np.nanmean([map_row(mm[f], TT[R2I[r]].astype(np.float32)) for r, f in zip(rids, fold)], 0).tolist()}
    for k, v in M.items(): rows[k] = np.nanmean([map_row(np.mean([MU[t][r] for t in v], 0), TT[R2I[r]].astype(np.float32)) for r in rids], 0).tolist()
    return dict(n=len(rids), rows=rows)
