"""REV P1 CPU analyses (protocol_log 2026-12-23): P1-5, P1-6(part), P1-7, P1-8, P1-11, P1-13, P1-17. Saved out-of-fold predictions only."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
V7 = E.V7; R = os.path.join(V7, 'stage_a', 'results'); T = E.T; R2I = E.R2I
OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'; os.makedirs(OUT, exist_ok=True)
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; ENS = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]
TOK = [t for t in ENS if 'ebrtok' in t]; EBR15 = ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]
C = {t: E.cst_oof(E.load(t)).set_index('rid') for t in sorted(set(ENS + EBR15 + ['odf_deeprt', 'odf_ebrtok_multi']))}
lab = [r for r in T['rid'] if np.isfinite(T['cst_label'][R2I[r]]) and 100 <= T['cst_label'][R2I[r]] <= 1200]
var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid')
rid = sorted(set(lab) & set.intersection(*[set(c.index) for c in C.values()]) & set(var.index) & set(hyb.index) & set(ens.index))
y = np.array([T['cst_label'][R2I[r]] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid]); fold = np.array([T['fold'][R2I[r]] for r in rid])
trial = np.array(['Prime' if T['arm'][R2I[r]] == 'Prime_FULL' else 'TREX-DME' for r in rid])
cal = lambda tags: np.mean([C[t].loc[rid, 'cal'].values for t in tags], 0)
M = {'Constant median': np.full(len(rid), np.nan), 'DeepRT': C['odf_deeprt'].loc[rid, 'cal'].values, 'Varadarajan (prob.)': var.loc[rid, 'p_cidme'].values,
     'Ebrahimi, single': C['odf_ebr'].loc[rid, 'cal'].values, 'Ebrahimi, 15 seeds': cal(EBR15), 'FundusThick-Multi (single)': C['odf_ebrtok_multi'].loc[rid, 'cal'].values,
     'FundusThick (15)': ens.loc[rid, 'cal'].values, 'FundusThick, 12 new networks only (P1-5)': cal(TOK), 'FundusThick+': hyb.loc[rid, 'cal'].values}
assert np.allclose(M['FundusThick (15)'], cal(ENS), atol=1e-6), 'ens15 file must equal the 15-member mean'
up = np.unique(pat); pidx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
def mets(s, m, prob=False):
    yy, ss = y[m], s[m]; out = {}
    out['AUROC'] = roc_auc_score(yy >= 300, ss) if 0 < (yy >= 300).mean() < 1 else np.nan
    if not prob and np.isfinite(ss).all(): out['r'] = pearsonr(yy, ss)[0]; out['MAE'] = np.abs(yy - ss).mean()
    return out
def ci(s, m, key, prob=False):
    v = []
    for b in B:
        mm = np.zeros(len(rid), bool); mm[b] = True; bb = b[m[b]]
        if len(bb) < 10 or not (0 < (y[bb] >= 300).mean() < 1): continue
        yy, ss = y[bb], s[bb]
        v.append(roc_auc_score(yy >= 300, ss) if key == 'AUROC' else pearsonr(yy, ss)[0] if key == 'r' else np.abs(yy - ss).mean())
    return np.percentile(v, [2.5, 97.5])
L = ['# REV P1 CPU analyses (protocol_log 2026-12-23)', '', f'{len(rid)} labelled visits, {len(up)} patients; ci-DME {yb.sum()} visits from {len(set(pat[yb]))} patients', '']
# ---- P1-7 per trial
med = np.median(y)
L += ['## P1-7 Within-trial results for every method (patient bootstrap 95% CI; Constant median = training-free reference)', '',
      '| Method | Set | n (ci-DME) | AUROC | r | MAE µm |', '|---|---|---|---|---|---|']
for nm, s in M.items():
    for tr in ('pooled', 'Prime', 'TREX-DME'):
        m = np.ones(len(rid), bool) if tr == 'pooled' else trial == tr
        if nm == 'Constant median':
            L.append(f'| {nm} | {tr} | {m.sum()} ({yb[m].sum()}) | 0.500 | – | {np.abs(y[m] - med).mean():.1f} |'); continue
        pr = nm.startswith('Varadarajan'); o = mets(s, m, pr); a = ci(s, m, 'AUROC')
        rr = f"{o['r']:.3f} [{ci(s, m, 'r')[0]:.3f}, {ci(s, m, 'r')[1]:.3f}]" if 'r' in o else '–'
        ma = f"{o['MAE']:.1f} [{ci(s, m, 'MAE')[0]:.1f}, {ci(s, m, 'MAE')[1]:.1f}]" if 'MAE' in o else '–'
        L.append(f"| {nm} | {tr} | {m.sum()} ({yb[m].sum()}) | {o['AUROC']:.3f} [{a[0]:.3f}, {a[1]:.3f}] | {rr} | {ma} |")
# trial-stratified AUROC (mean of the two within-trial AUROCs weighted by visits) for the 15-network model, as in the paper
for nm in ('FundusThick (15)', 'FundusThick, 12 new networks only (P1-5)', 'Ebrahimi, 15 seeds'):
    s = M[nm]; w = [(trial == t).sum() for t in ('Prime', 'TREX-DME')]; a = [roc_auc_score(yb[trial == t], s[trial == t]) for t in ('Prime', 'TREX-DME')]
    L.append(f'\nTrial-stratified AUROC (visit-weighted mean of within-trial AUROCs), {nm}: {np.average(a, weights=w):.3f}')
L.append(f'Trial membership alone (indicator) pooled AUROC: {roc_auc_score(yb, (trial == "TREX-DME").astype(float)):.3f}')
# ---- P1-13 and P1-11 uncertainty
sd = lambda tags: np.array([C[t].loc[rid, 'sd'].values for t in tags])
c15 = np.array([C[t].loc[rid, 'cal'].values for t in ENS]); s15 = sd(ENS); s15[[i for i, t in enumerate(ENS) if not 'ebrtok' in t]] = 0
U15 = np.sqrt(np.mean(s15 ** 2, 0) + c15.var(0)); U12 = np.sqrt(np.mean(sd(TOK) ** 2, 0) + c15.var(0))
ebr = np.array([C[t].loc[rid, 'cal'].values for t in EBR15])
Usaved = ens.loc[rid, 'sd'].values   # U as saved and used in thesis/paper: plain Ebrahimi members enter with sigma 60 (s = 0), not 0
S = {'U as used in the thesis (Ebrahimi members sigma 60)': Usaved, 'Constant width': np.ones(len(rid)), 'FundusThick spread (SD of 15 CSTs)': c15.std(0), 'Ebrahimi seed spread (SD of 15 seeds)': ebr.std(0),
     'U (15, three zero variances, as the text says)': U15, 'U (12 networks with a variance; P1-13)': U12}
pc = M['FundusThick (15)']
def conformal(score, mondrian, pc_=pc):
    lo, hi = np.zeros(len(rid)), np.zeros(len(rid)); bins = np.digitize(pc_, [280, 320]) if mondrian else np.zeros(len(rid), int)
    for k in np.unique(fold):
        te, tr = fold == k, fold != k
        for b in np.unique(bins):
            cal_ = tr & (bins == b); q = np.quantile(np.abs(y[cal_] - pc_[cal_]) / score[cal_], 0.95) if cal_.sum() > 5 else np.quantile(np.abs(y[tr] - pc_[tr]) / score[tr], 0.95)
            m = te & (bins == b); lo[m] = pc_[m] - q * score[m]; hi[m] = pc_[m] + q * score[m]
    return lo, hi
def iv(lo, hi):
    cov = (y >= lo) & (y <= hi); w = (hi - lo) / 2; a = 0.05; ws = (hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)
    return f'{100 * cov.mean():.1f} | {w.mean():.1f} | {ws.mean():.1f} | {100 * cov[y > 400].mean():.1f} | {100 * cov[yb].mean():.1f} | ' + ' / '.join(f'{100 * cov[fold == k].mean():.1f}' for k in np.unique(fold))
L += ['', '## P1-11 and P1-13 Conformal 95% intervals for every uncertainty score (calibration on the other four folds)', '',
      'Coverage % | half-width µm | Winkler score | coverage >400 µm | coverage ci-DME | coverage per fold', '',
      '| Score | Calibration | Coverage | Half-width | Winkler | >400 µm | ci-DME | per fold |', '|---|---|---|---|---|---|---|---|']
for nm, sc in S.items():
    for mo in (False, True): L.append(f"| {nm} | {'Mondrian (3 CST bins)' if mo else 'global'} | " + iv(*conformal(sc, mo)) + ' |')
L.append(f'\nGaussian ±1.96 U: saved U {100 * np.mean(np.abs(y - pc) <= 1.96 * Usaved):.1f}%, zero-variance U {100 * np.mean(np.abs(y - pc) <= 1.96 * U15):.1f}%, U12 {100 * np.mean(np.abs(y - pc) <= 1.96 * U12):.1f}%')
L.append('Central sigma: each network\'s sigma map is averaged over the central 9 x 9 cells (central_sd in eval_odf.py); U combines these per-network values.')
# ---- P1-17 referral at matched burden with CI
def curve(score, idx):
    o = idx[np.argsort(-score[idx])]; n = len(o); res = []
    for f in np.linspace(0, 0.5, 501):
        nref = int(round(f * n)); ref = np.zeros(n, bool); ref[:nref] = True; kept_pos = (~ref) & (pc[o] >= 300)
        res.append(((ref | kept_pos).mean(), ((ref | kept_pos) & (y[o] >= 300)).sum() / max((y[o] >= 300).sum(), 1)))
    return np.array(res)
def sens_at(score, idx, burden=0.241):
    c = curve(score, idx); ok = c[:, 0] <= burden + 1e-9; return c[ok, 1].max() if ok.any() else np.nan
allix = np.arange(len(rid)); pol = {'U': Usaved, 'predicted CST (thickest first)': pc}
base = {k: sens_at(v, allix) for k, v in pol.items()}; d = []
for b in B[:500]: d.append(sens_at(Usaved, b) - sens_at(pc, b))
lo_, hi_ = np.nanpercentile(d, [2.5, 97.5])
L += ['', '## P1-17 OCT referral at the same total OCT burden (24.1%)', '', *[f'- system sensitivity, rank by {k}: {100 * v:.1f}%' for k, v in base.items()],
      f'- difference U - CST: {100 * (base["U"] - base["predicted CST (thickest first)"]):+.1f} points, patient-bootstrap 95% CI [{100 * lo_:+.1f}, {100 * hi_:+.1f}] (500 resamples)']
open(f'{OUT}/REV_P1_CPU.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
