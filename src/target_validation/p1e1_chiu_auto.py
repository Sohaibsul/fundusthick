"""Chiu 2015 automatic DME outputs shipped with the Duke data, scored with exactly our metrics (subject-averaged boundary MAE vs
grader 1/2; pooled and per-B-scan fluid Dice; total thickness |diff|) next to our rule-based method and the U-Net (seed 0)."""
import glob, numpy as np, scipy.io as sio
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
UM = 3.87; R = {k: {} for k in ('chiu', 'rule', 'g2')}; T = {k: [] for k in R}; FL = {'chiu': [0, 0, 0], 'g2': [0, 0, 0]}; FB = {'chiu': [], 'g2': []}
def dice(a, b): return 2 * (a & b).sum() / (a.sum() + b.sum()) if (a.sum() + b.sum()) else np.nan
for si, f in enumerate(sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))):
    m = sio.loadmat(f); s = si
    for k in R: R[k][s] = {0: [], 7: []}
    for z in range(61):
        g1 = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(g1[0]) <= 0: continue
        g2 = m['manualLayers2'][:, :, z].astype(float); A = m['automaticLayersDME'][:, :, z].astype(float)
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm, bm = ns['boundaries'](b); ilm, bm = ns['clean'](ilm)[0], ns['clean'](bm)[0]
        preds = {'chiu': {0: A[0] - 1, 7: A[7] - 1}, 'rule': {0: ilm, 7: bm}, 'g2': {0: g2[0] - 1, 7: g2[7] - 1}}
        for k, pr in preds.items():
            for bd in (0, 7):
                p = pr[bd].astype(float); v = np.isfinite(g1[bd]) & (g1[bd] > 0) & np.isfinite(p) & (p >= 0); R[k][s][bd] += list(np.abs(p[v] - (g1[bd][v] - 1)))
            th = pr[7] - pr[0]; v = np.isfinite(g1[0]) & (g1[0] > 0) & (g1[7] > 0) & np.isfinite(th) & (pr[0] >= 0); T[k] += list(np.abs(th[v] - (g1[7][v] - g1[0][v])))
        F1 = np.nan_to_num(m['manualFluid1'][:, :, z]) > 0
        for k, Fp in (('chiu', np.nan_to_num(m['automaticFluidDME'][:, :, z]) > 0), ('g2', np.nan_to_num(m['manualFluid2'][:, :, z]) > 0)):
            FL[k][0] += (Fp & F1).sum(); FL[k][1] += Fp.sum(); FL[k][2] += F1.sum(); FB[k].append(dice(Fp, F1))
for k, nm in (('rule', 'Ours, rule-based'), ('chiu', 'Chiu 2015 automatic (DME KR+GTDP)'), ('g2', 'Grader 2 (inter-grader)')):
    il = np.mean([np.mean(R[k][s][0]) for s in R[k]]) * UM; b7 = np.mean([np.mean(R[k][s][7]) for s in R[k]]) * UM
    print(f'{nm:36s} ILM {il:5.1f} um | BM {b7:5.1f} um | total thickness |diff| {np.mean(T[k])*UM:5.1f} um')
for k in FL: print(f'fluid Dice vs grader 1, {k}: pooled {2*FL[k][0]/(FL[k][1]+FL[k][2]):.3f}, mean per B-scan {np.nanmean(FB[k]):.2f}')
