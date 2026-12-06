"""Signed error of the rule-based ILM/BM on Duke (pred - grader1), per subject, and split by fluid / no-fluid columns."""
import glob, numpy as np, scipy.io as sio
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
S = {0: [], 7: []}; F = {0: [[], []], 7: [[], []]}
for f in sorted(glob.glob(f'{"/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32"}/data/duke_dme/raw/2015_BOE_Chiu/*.mat')):
    m = sio.loadmat(f); per = {0: [], 7: []}
    for z in range(61):
        g = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(g[0]) <= 0: continue
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm, bm = ns['boundaries'](b); ilm, bm = ns['clean'](ilm)[0], ns['clean'](bm)[0]
        fl = (np.nan_to_num(m['manualFluid1'][:, :, z]) > 0).any(0)
        for k, p in ((0, ilm), (7, bm)):
            v = np.isfinite(g[k]) & (g[k] > 0) & np.isfinite(p); d = p[v] - (g[k][v] - 1); per[k] += list(d)
            F[k][0] += list(np.abs(d[fl[v]])); F[k][1] += list(np.abs(d[~fl[v]]))
    for k in (0, 7): S[k].append((f[-6:-4], np.mean(per[k]), np.median(per[k]), np.mean(np.abs(per[k]))))
for k, nm in ((0, 'ILM'), (7, 'BM')):
    print(nm, 'per subject (signed mean px, median px, MAE px):', ' '.join(f'{s}:{a:+.1f}/{b:+.1f}/{c:.1f}' for s, a, b, c in S[k]))
    allm = np.mean([x[1] for x in S[k]]); print(f'  mean signed bias {allm:+.2f} px ({allm*3.87:+.1f} um); MAE in fluid columns {np.mean(F[k][0])*3.87:.1f} um, non-fluid {np.mean(F[k][1])*3.87:.1f} um')
