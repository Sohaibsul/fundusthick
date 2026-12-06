"""Graph-search (GTDP-style, Chiu 2010) refinement of ILM and BM. No training. For each boundary, a minimum-cost left-to-right path
through a band of +-B px around the rule-based estimate; cost = 1 - normalised directional vertical gradient (ILM: dark-to-light going
down; BM: light-to-dark going down, i.e. the lower edge of the RPE / Bruch's complex); moves of at most 1 px per column (8-connected)."""
import numpy as np
from scipy import ndimage
def _path(cost, lo, hi, M=2, pen=3.0):
    """min-cost path; moves up to +-M px per column; soft band (cost + pen outside [lo, hi]) so the path never gets trapped."""
    H, W = cost.shape; ys = np.arange(H); band = lambda x: pen * ((ys < lo[x]) | (ys > hi[x]))
    D = cost[:, 0] + band(0); P = np.zeros((H, W), np.int16)
    for x in range(1, W):
        best = np.full(H, np.inf); arg = ys.copy()
        for d in range(-M, M + 1):
            src = np.clip(ys + d, 0, H - 1); c = D[src] + 0.05 * abs(d); m = c < best; best[m] = c[m]; arg[m] = src[m]
        D = best + cost[:, x] + band(x); P[:, x] = arg
    y = np.empty(W, int); y[-1] = int(D.argmin())
    for x in range(W - 1, 0, -1): y[x - 1] = P[y[x], x]
    return y.astype(float)
def refine(img, ilm0, bm0, band=10, sig=(2.0, 3.0)):
    a = img.astype(np.float32); s = ndimage.gaussian_filter(a, sig); gy = ndimage.sobel(s, axis=0)
    def norm(g): g = np.clip(g, 0, None); return g / (np.percentile(g, 99.5) + 1e-6)
    up, down = norm(gy), norm(-gy); H, W = a.shape; out = []
    for b0, g in ((ilm0, up), (bm0, down)):
        x = np.arange(W); ok = np.isfinite(b0)
        if ok.sum() < 20: out.append(np.full(W, np.nan)); continue
        b = np.interp(x, x[ok], b0[ok]); lo = np.clip(b - band, 0, H - 1).astype(int); hi = np.clip(b + band, 0, H - 1).astype(int)
        out.append(_path(1.0 - np.clip(g, 0, 1) + 1e-3, lo, hi))
    return out[0], out[1]


def refine_v3(img, ilm0, bm0):
    """P1-E1c LOSO-selected settings (fixed on Duke by leave-one-subject-out, all 10 folds agree): band 10, no second pass,
    sub-pixel parabolic peak, 5-column median; sigma (3,4) ILM, (2,3) BM; constant offsets ILM -0.41 px, BM +0.07 px (median of folds)."""
    a = img.astype(np.float32); H, W = a.shape; x = np.arange(W); out = []
    for b0, sig, sign, off in ((ilm0, (3.0, 4.0), 1, -0.41), (bm0, (2.0, 3.0), -1, 0.07)):
        ok = np.isfinite(b0)
        if ok.sum() < 20: out.append(np.full(W, np.nan)); continue
        g = sign * ndimage.sobel(ndimage.gaussian_filter(a, sig), axis=0); g = np.clip(g, 0, None); g = g / (np.percentile(g, 99.5) + 1e-6)
        b = np.interp(x, x[ok], b0[ok]); y = _path(1 - np.clip(g, 0, 1) + 1e-3, np.clip(b - 10, 0, H - 1).astype(int), np.clip(b + 10, 0, H - 1).astype(int))
        yi = np.clip(y.astype(int), 1, H - 2); c, l, r = g[yi, x], g[yi - 1, x], g[yi + 1, x]; den = l - 2 * c + r; safe = np.where(np.abs(den) > 1e-6, den, 1)
        y = yi + np.where(np.abs(den) > 1e-6, np.clip(0.5 * (l - r) / safe, -1, 1), 0)
        out.append(ndimage.median_filter(y, 5, mode='nearest') - off)
    return out[0], out[1]
