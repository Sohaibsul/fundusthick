"""REV P1 CPU analyses, part 2 (protocol_log 2026-12-23): P1-8 mean-map baseline, P1-9 thickened region with per-region thresholds,
P1-16 one visit per eye. Saved out-of-fold predictions only."""
import os, sys, re, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}   # read the target file once; repeated NpzFile access re-reads the whole array (RAM/time)
V7 = E.V7; R = os.path.join(V7, 'stage_a', 'results'); T = E.T; R2I = E.R2I; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; ENS = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]
def ssim(a, b, sigma=1.5):
    c1, c2 = 0.01 ** 2, 0.03 ** 2; f = lambda x: gaussian_filter(x, sigma); ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))
G = 56; yy, xx = np.mgrid[0:G, 0:G]
def geom(t):
    ok = np.isfinite(t); ys, xs = np.where(ok); mm = 6.0 / (xs.max() - xs.min() + 1); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    return ok, np.hypot(yy - cy, xx - cx) * mm, (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
def map_row(m, t):
    ok, rad, sl = geom(t); e = np.abs(m - t); a = np.clip((np.where(ok, t, m) - 150) / 450, 0, 1); b = np.clip((m - 150) / 450, 0, 1)
    mse = np.mean(((a - b)[ok]) ** 2)
    return [np.sqrt(np.mean(((m - t)[ok]) ** 2)), e[ok].mean(), ssim(a[sl], b[sl]), 10 * np.log10(1 / max(mse, 1e-12)),
            e[ok & (rad <= 0.5)].mean(), e[ok & (rad > 0.5) & (rad <= 1.5)].mean(), e[ok & (rad > 1.5) & (rad <= 3.0)].mean()]
def maps(tag):
    mu, sd = {}, {}
    for k in range(5):
        z = np.load(os.path.join(R, 'odf', f'{tag}_fold{k}.npz'), allow_pickle=True)
        rr, mm = z['test_rid'], z['test_mu']                       # read each array once (memory: OOM at 8 GB before)
        for i, r in enumerate(rr): mu[r] = mm[i].astype(np.float32)
    return mu, sd
MU = {t: maps(t)[0] for t in ENS}; MM, _ = maps('odf_ebrtok_multi')
rids = sorted(r for r in set.intersection(*[set(m) for m in MU.values()]) & set(MM) if np.isfinite(T['thick_fixed'][R2I[r]]).sum() >= 500)
fold = np.array([T['fold'][R2I[r]] for r in rids]); TG = {r: T['thick_fixed'][R2I[r]].astype(np.float32) for r in rids}
L = ['# REV P1 CPU analyses, part 2 (protocol_log 2026-12-23)', '']
# ---- P1-8 mean training-fold map baseline
allr = [r for r in T['rid'] if np.isfinite(T['thick_fixed'][R2I[r]]).sum() >= 500]; afold = np.array([T['fold'][R2I[r]] for r in allr])
meanmap = {k: np.nanmean(np.stack([T["thick_fixed"][R2I[r]].astype(np.float32) for r, f in zip(allr, afold) if f != k]), 0) for k in range(5)}
rows = {'Mean map of the other four folds (baseline)': [map_row(meanmap[f], TG[r]) for r, f in zip(rids, fold)],
        'FundusThick (15), mean of the maps': [map_row(np.mean([MU[t][r] for t in ENS], 0), TG[r]) for r in rids]}
L += ['## P1-8 Thickness-map baseline', '', f'{len(rids)} test visits with >= 500 valid target cells', '',
      '| Model | RMSE | MAE | SSIM | PSNR | Centre MAE | Inner MAE | Outer MAE |', '|---|---|---|---|---|---|---|---|']
for nm, v in rows.items(): L.append(f'| {nm} | ' + ' | '.join(f'{x:.2f}' if j in (2,) else f'{x:.1f}' for j, x in enumerate(np.nanmean(np.array(v), 0))) + ' |')
# ---- P1-9 thickened region: 300 um everywhere vs per-region thresholds (mean + 2 SD of training-fold targets of visits without ci-DME)
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
def region_idx(t):
    ok, rad, _ = geom(t); reg = np.full(t.shape, -1); reg[ok & (rad <= 0.5)] = 0; reg[ok & (rad > 0.5) & (rad <= 1.5)] = 1; reg[ok & (rad > 1.5) & (rad <= 3.0)] = 2; reg[ok & (rad > 3.0)] = 3
    return reg
REG = {r: region_idx(TG[r]) for r in rids}
def thr_fold(k):
    tr = [r for r in allr if T['fold'][R2I[r]] != k and np.isfinite(lab[r]) and lab[r] < 300]; vals = {g: [] for g in range(4)}
    for r in tr:
        t = T['thick_fixed'][R2I[r]].astype(np.float32); reg = region_idx(t)
        for g in range(4): vals[g].append(t[reg == g])
    return {g: float(np.mean(np.concatenate(vals[g])) + 2 * np.std(np.concatenate(vals[g]))) for g in range(4)}
TH = {k: thr_fold(k) for k in range(5)}
L += ['', '## P1-9 Thickened region from the IR image (prediction: FundusThick-Multi mean map; out of fold)', '',
      'Per-region thresholds (mean + 2 SD of training-fold targets, visits without ci-DME): ' + '; '.join(f'fold {k}: ' + '/'.join(f'{v:.0f}' for v in TH[k].values()) for k in range(5)) + ' (centre/inner/outer/rest, µm)', '',
      '| Rule | Thickened cells % | Pooled AUPR of mu | Dice (pooled) | Dice per visit | Dice if every cell is called thickened |', '|---|---|---|---|---|---|']
for rule in ('300 µm everywhere', 'per-region thresholds'):
    Y, P, S, dv = [], [], [], []
    for r, f in zip(rids, fold):
        t, m, reg = TG[r], MM[r], REG[r]; ok = reg >= 0
        thr = np.full(t.shape, 300.0) if rule.startswith('300') else np.vectorize(lambda g: TH[f].get(int(g), 300.0))(reg)
        yv, pv = (t >= thr)[ok], (m >= thr)[ok]; Y.append(yv); P.append(pv); S.append((m - thr)[ok])
        if yv.sum() + pv.sum() > 0: dv.append(2 * (yv & pv).sum() / (yv.sum() + pv.sum()))
    Y, P, S = np.concatenate(Y), np.concatenate(P), np.concatenate(S)
    L.append(f'| {rule} | {100 * Y.mean():.1f} | {average_precision_score(Y, S):.3f} | {2 * (Y & P).sum() / (Y.sum() + P.sum()):.3f} | {np.mean(dv):.3f} | {2 * Y.sum() / (Y.sum() + len(Y)):.3f} |')
# ---- P1-16 one visit per eye (first labelled visit in time)
idx = pd.read_csv('/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/common/splits/olives_index_v2.csv').set_index('rid')
ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid'); var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid')
C = {t: E.cst_oof(E.load(t)).set_index('rid') for t in ['odf_deeprt', 'odf_ebr'] + ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]}
labr = [r for r in ens.index if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and r in var.index]
vnum = lambda v: int(re.sub(r'\D', '', v)); df = idx.loc[labr, ['patient_id', 'eye', 'visit']].copy(); df['vn'] = df.visit.map(vnum)
first = df.sort_values('vn').groupby(['patient_id', 'eye']).head(1).index.values
y = np.array([lab[r] for r in first]); yb = y >= 300; pat = idx.loc[first, 'patient_id'].values
M = {'DeepRT': C['odf_deeprt'].loc[first, 'cal'].values, 'Varadarajan (prob.)': var.loc[first, 'p_cidme'].values, 'Ebrahimi, single': C['odf_ebr'].loc[first, 'cal'].values,
     'Ebrahimi, 15 seeds': np.mean([C[t].loc[first, 'cal'].values for t in ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]], 0), 'FundusThick (15)': ens.loc[first, 'cal'].values}
up = np.unique(pat); pid = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([pid[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
L += ['', f'## P1-16 One visit per eye (first labelled visit in time): {len(first)} eyes of {len(up)} patients, {yb.sum()} with ci-DME', '',
      '| Method | AUROC [95% CI] | r | MAE µm |', '|---|---|---|---|']
for nm, s in M.items():
    a = roc_auc_score(yb, s); ab = np.percentile([roc_auc_score(yb[b], s[b]) for b in B if 0 < yb[b].mean() < 1], [2.5, 97.5])
    pr = nm.startswith('Varadarajan'); L.append(f'| {nm} | {a:.3f} [{ab[0]:.3f}, {ab[1]:.3f}] | ' + ('– | –' if pr else f'{pearsonr(y, s)[0]:.3f} | {np.abs(y - s).mean():.1f}') + ' |')
open(f'{OUT}/REV_P1_CPU2.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
