"""Paper 1 figure: thickened region with per-ETDRS-region thresholds (P1-9 rule). Visits: one per clinical-CST band (<300, 300-400, >=400 um),
numpy default_rng(0) among labelled visits; prediction = FundusThick-Multi out-of-fold mean map (as in REV_P1_CPU2)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
Z = np.load(f'{V7}/cache/odf_targets.npz', allow_pickle=True); TG = Z['thick_fixed'].astype(np.float32); FOLD = Z['fold']; LAB = Z['cst_label']; RID = list(Z['rid']); R2I = {r: i for i, r in enumerate(RID)}
MM = {}
for k in range(5):
    z = np.load(f'{V7}/stage_a/results/odf/odf_ebrtok_multi_fold{k}.npz', allow_pickle=True)
    for r, m in zip(z['test_rid'], z['test_mu']): MM[int(r)] = m.astype(np.float32)
G = 56; yy, xx = np.mgrid[0:G, 0:G]
def region_idx(t):
    ok = np.isfinite(t); ys, xs = np.where(ok); mm = 6.0 / (xs.max() - xs.min() + 1); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    rad = np.hypot(yy - cy, xx - cx) * mm; reg = np.full(t.shape, -1); reg[ok & (rad <= 0.5)] = 0; reg[ok & (rad > 0.5) & (rad <= 1.5)] = 1; reg[ok & (rad > 1.5) & (rad <= 3.0)] = 2; reg[ok & (rad > 3.0)] = 3
    return reg
TH = {}
for k in range(5):
    vals = {g: [] for g in range(4)}
    for i in np.where((FOLD != k) & np.isfinite(LAB) & (LAB < 300))[0]:
        t = TG[i]; reg = region_idx(t)
        for g in range(4): vals[g].append(t[reg == g])
    TH[k] = {g: float(np.mean(np.concatenate(vals[g])) + 2 * np.std(np.concatenate(vals[g]))) for g in range(4)}
lab_ok = [r for r in RID if np.isfinite(LAB[R2I[r]]) and 100 <= LAB[R2I[r]] <= 1200 and int(r) in MM]
rng = np.random.default_rng(0); pick = []
for lo, hi in ((0, 300), (300, 400), (400, 2000)):
    c = [r for r in lab_ok if lo <= LAB[R2I[r]] < hi]; pick.append(c[rng.integers(len(c))])
fig, ax = plt.subplots(3, 4, figsize=(12, 9.3), gridspec_kw=dict(wspace=0.05, hspace=0.25))
cm = ListedColormap(['#2E7D32', '#E53935', '#1E88E5'])
for row, r in enumerate(pick):
    i = R2I[r]; t = TG[i]; m = MM[int(r)]; reg = region_idx(t); th = np.full(t.shape, np.nan)
    for g in range(4): th[reg == g] = TH[int(FOLD[i])][g]
    ok = reg >= 0; tt = ok & (t > th); pp = ok & (m > th); ys, xs = np.where(ok); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    ir = np.load(f'{V6}/cache/olives_u8_v2/{r}.npz')['ir']
    dice = 2 * (tt & pp).sum() / max(tt.sum() + pp.sum(), 1) if (tt.sum() + pp.sum()) else np.nan
    ax[row, 0].imshow(ir); ax[row, 0].set_title(f'IR input · clinical CST {LAB[i]:.0f} µm', fontsize=10)
    ax[row, 1].imshow(np.where(ok, t, np.nan)[sl], cmap='turbo', vmin=200, vmax=500); ax[row, 1].contour(tt[sl], [0.5], colors='white', linewidths=1.4)
    ax[row, 1].set_title(f'OCT target · thickened {100 * tt[ok].mean():.0f}% of cells', fontsize=10)
    im = ax[row, 2].imshow(np.where(ok, m, np.nan)[sl], cmap='turbo', vmin=200, vmax=500); ax[row, 2].contour(pp[sl], [0.5], colors='white', linewidths=1.4)
    ax[row, 2].set_title(f'Prediction (IR only) · {100 * pp[ok].mean():.0f}%', fontsize=10)
    ov = np.full(t.shape, np.nan); ov[ok & tt & pp] = 0; ov[ok & pp & ~tt] = 1; ov[ok & tt & ~pp] = 2
    ax[row, 3].imshow(np.where(ok, 0.92, np.nan)[sl], cmap='gray', vmin=0, vmax=1); ax[row, 3].imshow(ov[sl], cmap=cm, vmin=0, vmax=2, interpolation='nearest')
    ax[row, 3].set_title('Agreement · Dice ' + ('n/a (none thickened)' if np.isnan(dice) else f'{dice:.2f}'), fontsize=10)
    for a in ax[row]: a.set_xticks([]); a.set_yticks([])
cax = fig.add_axes([0.32, 0.055, 0.28, 0.012]); fig.colorbar(im, cax=cax, orientation='horizontal').set_label('thickness (µm); white contour = thickened region', fontsize=9)
for j, (c, l) in enumerate([('#2E7D32', 'both'), ('#E53935', 'predicted only'), ('#1E88E5', 'target only')]): fig.text(0.62 + j * 0.10, 0.058, '■ ' + l, color=c, fontsize=9.5)
fig.suptitle('Thickened region with per-ETDRS-region thresholds (mean + 2 SD of training-fold visits without ci-DME), out of fold', fontsize=11.5, y=0.95)
out = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/papers/p1/figs/fig_p1_region.pdf'; fig.savefig(out, bbox_inches='tight'); fig.savefig(out.replace('.pdf', '.png'), dpi=110, bbox_inches='tight', facecolor='white'); print(pick, [LAB[R2I[r]] for r in pick])
