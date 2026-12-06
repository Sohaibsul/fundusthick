"""P1-E1c: LOSO-selected graph-search boundaries on Duke DME (no training). See protocol_log.md."""
import glob, sys, itertools, numpy as np, scipy.io as sio
from scipy import ndimage
from multiprocessing import Pool
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code'); from gtdp_boundaries import _path
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
UM = 3.87
CFG = list(itertools.product([(1.0, 2.0), (2.0, 3.0), (3.0, 4.0)], [6, 10], [0, 1], [0, 1], [0, 5]))
def edge(a, sig, sign):
    g = sign * ndimage.sobel(ndimage.gaussian_filter(a, sig), axis=0); g = np.clip(g, 0, None); return g / (np.percentile(g, 99.5) + 1e-6)
def trace(a, b0, sign, cfg):
    sig, band, two, sub, med = cfg; H, W = a.shape; x = np.arange(W); ok = np.isfinite(b0)
    if ok.sum() < 20: return np.full(W, np.nan)
    b = np.interp(x, x[ok], b0[ok]); g = edge(a, sig, sign)
    y = _path(1 - np.clip(g, 0, 1) + 1e-3, np.clip(b - band, 0, H - 1).astype(int), np.clip(b + band, 0, H - 1).astype(int))
    if two:
        g = edge(a, (1.0, 1.5), sign); y = _path(1 - np.clip(g, 0, 1) + 1e-3, np.clip(y - 3, 0, H - 1).astype(int), np.clip(y + 3, 0, H - 1).astype(int))
    if sub:
        yi = np.clip(y.astype(int), 1, H - 2); c, l, r = g[yi, x], g[yi - 1, x], g[yi + 1, x]; den = l - 2 * c + r
        y = yi + np.where(np.abs(den) > 1e-6, np.clip(0.5 * (l - r) / np.where(np.abs(den) > 1e-6, den, 1), -1, 1), 0)
    if med: y = ndimage.median_filter(y, med, mode='nearest')
    return y
def subject(f):
    m = sio.loadmat(f); out = []
    for z in range(61):
        g1 = m['manualLayers1'][:, :, z].astype(float); g2 = m['manualLayers2'][:, :, z].astype(float)
        if np.nansum(g1[0]) <= 0: continue
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm0, bm0 = ns['boundaries'](b); ilm0, bm0 = ns['clean'](ilm0)[0], ns['clean'](bm0)[0]
        a = b.astype(np.float32); P = np.stack([np.stack([trace(a, ilm0, 1, c), trace(a, bm0, -1, c)]) for c in CFG])  # (cfg, 2, W)
        out.append((P, g1, g2))
    return out
if __name__ == '__main__':
    fs = sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))
    with Pool(10) as p: S = p.map(subject, fs)
    nS = len(S)
    def signed(s, k, ci, gi):  # signed errors (px) of boundary k (0 ILM, 1 BM), config ci, grader gi
        r = []
        for P, g1, g2 in S[s]:
            g = (g1, g2)[gi][(0, 7)[k]]; v = np.isfinite(g) & (g > 0) & np.isfinite(P[ci, k]); r.append(P[ci, k][v] - (g[v] - 1))
        return np.concatenate(r)
    E = {(s, k, ci): signed(s, k, ci, 0) for s in range(nS) for k in (0, 1) for ci in range(len(CFG))}
    res = {0: [], 1: []}; chosen = {0: [], 1: []}; PRED = {}
    for t in range(nS):
        tr = [s for s in range(nS) if s != t]
        for k in (0, 1):
            best = None
            for ci in range(len(CFG)):
                off = np.median(np.concatenate([E[(s, k, ci)] for s in tr])); sc = np.mean([np.mean(np.abs(E[(s, k, ci)] - off)) for s in tr])
                if best is None or sc < best[0]: best = (sc, ci, off)
            _, ci, off = best; chosen[k].append((CFG[ci], round(float(off), 2))); PRED[(t, k)] = (ci, off)
    for gi, gn in ((0, 'grader 1'), (1, 'grader 2')):
        e = {0: [], 1: []}; T = []
        for t in range(nS):
            for k in (0, 1): ci, off = PRED[(t, k)]; e[k].append(np.mean(np.abs(signed(t, k, ci, gi) - off)))
            for P, g1, g2 in S[t]:
                g = (g1, g2)[gi]; il = P[PRED[(t, 0)][0], 0] - PRED[(t, 0)][1]; bm = P[PRED[(t, 1)][0], 1] - PRED[(t, 1)][1]
                v = (g[0] > 0) & (g[7] > 0) & np.isfinite(il) & np.isfinite(bm); T += list(np.abs((bm - il)[v] - (g[7] - g[0])[v]))
        print(f'LOSO vs {gn}: ILM {np.mean(e[0])*UM:.2f} um | BM {np.mean(e[1])*UM:.2f} um | thickness {np.mean(T)*UM:.2f} um')
    for k, nm in ((0, 'ILM'), (1, 'BM')): print(nm, 'configs chosen per fold:', chosen[k])
    print('P1E1C_DONE')
