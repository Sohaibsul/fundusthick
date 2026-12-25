"""Paper 1 Fig. seg: Duke B-scans (grader 1, rule-based v1, graph-search v3, fluid g1 vs U-Net) and OLIVES en-face thickened region."""
import glob, os, sys, numpy as np, scipy.io as sio, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import norm
P = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; sys.path.insert(0, f'{P}/code'); from gtdp_boundaries import refine_v3
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns); boundaries = ns['boundaries']
FLUID = os.environ.get('FLUID') == '1'; OUT = f'{P}/papers/thesis_figs/fig_thesis_seg_fluid' if FLUID else f'{P}/papers/p1/figs/fig_p1_seg'
fs = sorted(glob.glob(f'{P}/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))
# pick the two annotated B-scans (different subjects) with the most grader-1 fluid that have a U-Net prediction
cand = []
for si, f in enumerate(fs):
    m = sio.loadmat(f)
    for z in range(m['images'].shape[2]):
        L = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(L[0]) > 0 and glob.glob(f'{P}/runs/duke_unet_s0/pred_s{si}_z{z}.npz'): cand.append((np.nansum(np.nan_to_num(m['manualFluid1'][:, :, z]) > 0), si, z))
cand.sort(reverse=True); pick, used = [], set()
for n, si, z in cand:
    if si not in used: pick.append((si, z)); used.add(si)
    if len(pick) == 2: break
# OLIVES: one ci-DME and one partly thickened visit (out-of-fold v3 ebrx seed 0)
T = np.load(f'{P}/stage_a_v3/cache/odf_targets.npz', allow_pickle=True); I = {r: i for i, r in enumerate(T['rid'])}
MU, SD, RID = [], [], []
for k in range(5):
    z = np.load(f'{P}/stage_a_v3/results/odf/v3_ebrx_fold{k}.npz', allow_pickle=True); MU.append(z['test_mu']); SD.append(z['test_sd']); RID.append(z['test_rid'])
MU, SD, RID = np.concatenate(MU).astype(np.float32), np.concatenate(SD).astype(np.float32), np.concatenate(RID)
cst = T['cst_label'].astype(float); ix = np.array([I[r] for r in RID]); y = T['thick_fixed'][ix].astype(np.float32)
frac = np.nanmean(y > 300, (1, 2)); ok = np.isfinite(cst[ix])
o1 = np.where(ok & (cst[ix] > 400))[0]; o1 = o1[np.argmin(np.abs(frac[o1] - 0.8))]
o2 = np.where(ok & (cst[ix] > 260) & (cst[ix] < 300))[0]; o2 = o2[np.argmin(np.abs(frac[o2] - 0.35))]
fig = plt.figure(figsize=(12, 6.6)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.18, wspace=0.05)
for j, (si, zz) in enumerate(pick):
    m = sio.loadmat(fs[si]); im = m['images'][:, :, zz].astype(np.uint8).copy(); im[im == 255] = 0
    g = m['manualLayers1'][:, :, zz].astype(float); cols = np.where(np.isfinite(g[0]) & (g[0] > 0))[0]; c0, c1 = cols.min(), cols.max()
    ilm, bm = boundaries(im); ilm3, bm3 = refine_v3(im, ilm.astype(float), bm.astype(float)); pr = np.load(f'{P}/runs/duke_unet_s0/pred_s{si}_z{zz}.npz')
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); x = np.arange(c0, c1 + 1)
    rows = np.concatenate([g[0, cols], g[7, cols]]) - 1; r0, r1 = int(max(0, np.nanmin(rows) - 40)), int(min(im.shape[0], np.nanmax(rows) + 40))
    ax.imshow(im[r0:r1, c0:c1 + 1], cmap='gray', extent=(c0, c1 + 1, r1, r0), aspect='auto')
    from p1e1_rescore_unet_inside import inside_mask
    fl = ((pr['fluid'] > 0.5) if pr['fluid'].dtype != bool else pr['fluid']) & inside_mask(pr['reg']); fl = fl[r0:r1, c0:c1 + 1].astype(float)
    if FLUID: ax.imshow(np.ma.masked_where(fl == 0, fl), cmap='spring', alpha=0.45, extent=(c0, c1 + 1, r1, r0), aspect='auto')
    F1 = (np.nan_to_num(m['manualFluid1'][:, :, zz]) > 0)[r0:r1, c0:c1 + 1].astype(float)
    if FLUID and F1.any(): ax.contour(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1) + 0.5, F1, [0.5], colors='yellow', linewidths=0.8)
    for b, (a1, a3) in ((0, (ilm, ilm3)), (7, (bm, bm3))):
        ax.plot(x, g[b, x] - 1, color='lime', lw=1.0, label='grader 1' if b == 0 else None)
        ax.plot(x, np.asarray(a1, float)[x], color='red', lw=0.8, ls='--', label='rule-based (v1)' if b == 0 else None)
        ax.plot(x, np.asarray(a3, float)[x], color='cyan', lw=0.8, label='graph search, LOSO (v3)' if b == 0 else None)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'Duke DME, patient {si + 1}, B-scan {zz + 1}', fontsize=9)
    if j == 0: ax.legend(loc='lower left', fontsize=7, framealpha=0.7)
for j, o in enumerate((o1, o2)):
    r = RID[o]; ir = np.load(f'/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/olives_u8_v2/{r}.npz')['ir']; t = y[o]; mu, sd = MU[o], np.maximum(SD[o], 1e-3)
    p = 1 - norm.cdf((300 - mu) / sd); p = np.where(np.isfinite(t), p, np.nan); tm = np.where(np.isfinite(t), (t > 300).astype(float), np.nan)
    sub = gs[1, 2 * j:2 * j + 2].subgridspec(1, 3, wspace=0.03)
    ex = (0, 224, 224, 0)
    a = fig.add_subplot(sub[0]); a.imshow(ir[..., 0] if ir.ndim == 3 else ir, cmap='gray'); a.set_title(f'IR (clinical CST {cst[ix[o]]:.0f} µm)', fontsize=8)
    b = fig.add_subplot(sub[1]); b.imshow(ir[..., 0] if ir.ndim == 3 else ir, cmap='gray'); b.imshow(np.ma.masked_invalid(tm), cmap='Reds', vmin=0, vmax=1.3, alpha=0.6, extent=ex); b.set_title('OCT target >300 µm', fontsize=8)
    c = fig.add_subplot(sub[2]); c.imshow(ir[..., 0] if ir.ndim == 3 else ir, cmap='gray'); im_ = c.imshow(np.ma.masked_invalid(p), cmap='magma', vmin=0, vmax=1, alpha=0.7, extent=ex)
    c.contour(np.arange(56) * 4 + 2, np.arange(56) * 4 + 2, np.nan_to_num(p), [0.5], colors='cyan', linewidths=0.8); c.set_title('predicted p, 0.5 contour', fontsize=8)
    for q in (a, b, c): q.set_xticks([]); q.set_yticks([])
os.makedirs(os.path.dirname(OUT), exist_ok=True); fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', dpi=110, bbox_inches='tight')
print('picked', pick, RID[o1], RID[o2])
