"""Re-score saved Duke U-Net predictions with a robust boundary read-out: per column, the longest contiguous run of retina
classes (1..7) gives ILM (first row) and BM (last row + 1). The first version took the first pixel with class >= 1 / == 8,
which isolated noise pixels in the vitreous / choroid break. Fluid: largest-run masking (fluid only inside the retina run)."""
import glob, sys, json, numpy as np, scipy.io as sio
UM = 3.87; seed = sys.argv[1]; P = f'/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/runs/duke_unet_s{seed}'
raw = {}; res = []
for f in sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat')): raw[len(raw)] = sio.loadmat(f)
def run_bounds(reg):
    H, W = reg.shape; ilm = np.full(W, np.nan); bm = np.full(W, np.nan); inside = np.zeros_like(reg, bool)
    for x in range(W):
        r = (reg[:, x] >= 1) & (reg[:, x] <= 7); d = np.diff(np.concatenate([[0], r.astype(int), [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(st): k = np.argmax(en - st); ilm[x], bm[x] = st[k], en[k]; inside[st[k]:en[k], x] = True
    return ilm, bm, inside
for p in sorted(glob.glob(f'{P}/pred_s*_z*.npz')):
    s, z = map(int, p.split('pred_s')[1][:-4].split('_z')); q = np.load(p); reg, fl = q['reg'], q['fluid'] > 127
    m = raw[s]; ilm, bm, inside = run_bounds(reg); fl = fl & inside; e = {}
    for gn, L, FG in (('g1', m['manualLayers1'][:, :, z].astype(float), np.nan_to_num(m['manualFluid1'][:, :, z]) > 0), ('g2', m['manualLayers2'][:, :, z].astype(float), np.nan_to_num(m['manualFluid2'][:, :, z]) > 0)):
        for b, pr in ((0, ilm), (7, bm)):
            v = np.isfinite(L[b]) & (L[b] > 0) & np.isfinite(pr); e[f'{b}_{gn}'] = float(np.abs(pr[v] - (L[b][v] - 1)).mean()) if v.any() else np.nan
        e[f'fl_{gn}'] = [int((fl & FG).sum()), int(fl.sum()), int(FG.sum())]
    res.append(dict(s=s, z=z, **e))
out = {}
for key, nm in (('0', 'ILM'), ('7', 'BM')):
    for g in ('g1', 'g2'):
        per = [np.nanmean([r[f'{key}_{g}'] for r in res if r['s'] == s]) for s in sorted({r['s'] for r in res})]; out[f'{nm} vs {g}'] = float(np.mean(per) * UM)
for g in ('g1', 'g2'):
    t = np.array([r[f'fl_{g}'] for r in res]).sum(0); out[f'fluid Dice vs {g}'] = float(2 * t[0] / max(t[1] + t[2], 1))
print(seed, json.dumps(out)); json.dump(out, open(f'{P}/rescored.json', 'w'), indent=1)
