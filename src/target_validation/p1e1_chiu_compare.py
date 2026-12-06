"""Metrics in Chiu 2015 style: (a) fluid Dice as mean over B-scans (Chiu Table 6), U-Net seed 0 vs grader 1, and grader 1 vs 2;
(b) total retinal thickness (ILM->BM) absolute difference per column, rule-based vs grader 1 and grader 2 vs grader 1."""
import glob, numpy as np, scipy.io as sio
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
P = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/runs/duke_unet_s0'; dU, dG, tR, tG = [], [], [], []
def dice(a, b): return 2 * (a & b).sum() / (a.sum() + b.sum()) if (a.sum() + b.sum()) else np.nan
for si, f in enumerate(sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))):
    m = sio.loadmat(f)
    for z in range(61):
        g1 = m['manualLayers1'][:, :, z].astype(float); g2 = m['manualLayers2'][:, :, z].astype(float)
        if np.nansum(g1[0]) <= 0: continue
        F1, F2 = np.nan_to_num(m['manualFluid1'][:, :, z]) > 0, np.nan_to_num(m['manualFluid2'][:, :, z]) > 0
        q = np.load(f'{P}/pred_s{si}_z{z}.npz'); reg = q['reg']; fl = q['fluid'] > 127
        inside = (reg >= 1) & (reg <= 7); dU.append(dice(fl & inside, F1)); dG.append(dice(F2, F1))
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm, bm = ns['boundaries'](b); ilm, bm = ns['clean'](ilm)[0], ns['clean'](bm)[0]
        T1, T2, TR = g1[7] - g1[0], g2[7] - g2[0], bm - ilm
        v = np.isfinite(T1) & (g1[0] > 0) & (g1[7] > 0) & np.isfinite(TR); tR += list(np.abs(TR[v] - T1[v]))
        w = v & np.isfinite(T2) & (g2[0] > 0) & (g2[7] > 0); tG += list(np.abs(T2[w] - T1[w]))
print(f'fluid Dice, mean over B-scans with fluid: U-Net seed0 vs g1 {np.nanmean(dU):.2f}, g2 vs g1 {np.nanmean(dG):.2f}  (n={np.sum(np.isfinite(dU))})')
print(f'total retinal thickness |diff| vs grader 1: rule-based {np.mean(tR)*3.87:.1f} um, grader 2 {np.mean(tG)*3.87:.1f} um')
