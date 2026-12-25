"""REV P1-EXT (pre-registered): choose the SLO intensity preprocessing on VALIDATION (Pearson r of FundusThick (15) predicted vs OCT-derived
central thickness; ties within 0.01 keep 'none'); set the OCT-thick threshold (top 10% of OCT central thickness on Validation)."""
import json, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/results/fairvision'
E = ['f', 'zs', 'rfg', 'dinol']; FT = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2'] + [{'f': 'odf_ebrtok'}.get(e, f'odf_ebrtok_{e}') + ('' if s == 0 else f'_s{s}') for e in E for s in range(3)]
yy, xx = np.mgrid[0:56, 0:56]; disc = np.hypot(yy - 28, xx - 28) <= 3
def ref(split, ids):
    z = [np.load(f'{R}/ref/{split}/{i}.npz') for i in ids]
    return np.array([float(a['c_thick']) for a in z]), np.array([float(a['invalid']) for a in z]), np.array([float(a['slo_mean']) for a in z])
out = {}
for var in ('none', 'msd'):
    P = f'{R}/pred/v1_Validation_{var}'; ids = np.load(f'{R}/tokens/Validation_{var}/ids.npy')
    mu = np.mean([np.load(f'{P}/{t}.npy').astype(np.float32) for t in FT], 0); pc = mu[:, disc].mean(1)
    c, inv, sm = ref('Validation', ids); keep = np.isfinite(c) & (inv <= 0.15) & (sm >= 10)
    out[var] = dict(r=float(np.corrcoef(pc[keep], c[keep])[0, 1]), n=int(keep.sum()), n_all=len(ids)); thick_thr = float(np.percentile(c[keep], 90))
chosen = 'msd' if out['msd']['r'] > out['none']['r'] + 0.01 else 'none'
res = dict(validation=out, chosen=chosen, oct_thick_threshold_px=thick_thr); json.dump(res, open(f'{R}/choice.json', 'w'), indent=1); print(res)
