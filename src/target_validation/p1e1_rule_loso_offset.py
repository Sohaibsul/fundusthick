"""What a constant per-boundary offset would give: offset learned on 9 subjects (median signed error), applied to the 10th (LOSO).
Analysis only; the OLIVES targets are NOT changed by this script."""
import glob, numpy as np, scipy.io as sio
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
D = {0: {}, 7: {}}
for f in sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat')):
    m = sio.loadmat(f); s = f[-6:-4]; D[0][s] = []; D[7][s] = []
    for z in range(61):
        g = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(g[0]) <= 0: continue
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm, bm = ns['boundaries'](b); ilm, bm = ns['clean'](ilm)[0], ns['clean'](bm)[0]
        for k, p in ((0, ilm), (7, bm)):
            v = np.isfinite(g[k]) & (g[k] > 0) & np.isfinite(p); D[k][s].append(p[v] - (g[k][v] - 1))
for k, nm in ((0, 'ILM'), (7, 'BM')):
    subs = sorted(D[k]); before, after = [], []
    for s in subs:
        off = np.median(np.concatenate([np.concatenate(D[k][t]) for t in subs if t != s])); off = np.round(off)
        e = np.concatenate(D[k][s]); before.append(np.abs(e).mean()); after.append(np.abs(e - off).mean())
    print(f'{nm}: MAE {np.mean(before)*3.87:.1f} um -> {np.mean(after)*3.87:.1f} um with a LOSO integer offset')
