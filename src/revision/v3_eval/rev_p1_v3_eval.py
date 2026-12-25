"""REV P1-1 (pre-registered): all methods retrained on v3 targets; main tables move to v3 whatever the result.
Same read-out as the paper: per-network validation-fold linear calibration (ev_odf.cst_oof), centre rule, 759 labelled visits.
Outputs pooled / within-trial / trial-stratified AUROC, r, MAE for v1 and v3 and paired patient bootstrap (2000, seed 0) of v3 - v1."""
import os, sys, numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I
V1 = E.RD; V3 = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/stage_a_v3/results/odf'
TOK1 = {'f': 'odf_ebrtok', 'zs': 'odf_ebrtok_zs', 'rfg': 'odf_ebrtok_rfg', 'dinol': 'odf_ebrtok_dinol'}
def s_(t, s): return t + ('' if s == 0 else f'_s{s}')
M1 = {'DeepRT': ['odf_deeprt'], 'Ebrahimi, single': ['odf_ebr'], 'Ebrahimi, seed average': ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)],
      'FundusThick, single network': ['odf_ebrtok_multi'], 'FundusThick, token networks only': [s_(t, s) for t in TOK1.values() for s in range(3)],
      'FundusThick, without biomarker labels': ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2'] + [f'rev_tok_{e}_nobm_s{s}' for e in TOK1 for s in range(3)]}
M1['FundusThick'] = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2'] + M1['FundusThick, token networks only']
M3 = {'DeepRT': ['v3_deeprt'], 'Ebrahimi, single': ['v3_ebr'], 'Ebrahimi, seed average': ['v3_ebr'] + [f'v3_ebr_s{s}' for s in range(1, 15)],
      'FundusThick, single network': ['v3_multi'], 'FundusThick, token networks only': [s_(f'v3_ebrtok_{e}', s) for e in TOK1 for s in range(3)],
      'FundusThick, without biomarker labels': ['v3_ebr', 'v3_ebr_s1', 'v3_ebr_s2'] + [f'v3_lf_{e}_s{s}' for e in TOK1 for s in range(3)]}
M3['FundusThick'] = ['v3_ebr', 'v3_ebr_s1', 'v3_ebr_s2'] + M3['FundusThick, token networks only']
def C(rd, tags):
    E.RD = rd; return {t: E.cst_oof(E.load(t)).set_index('rid') for t in sorted(set(sum(tags.values(), [])))}
C1, C3 = C(V1, M1), C(V3, M3)
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in list(C1.values()) + list(C3.values()))]
y = np.array([lab[r] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid])
tr = np.array(['Prime' if T['arm'][R2I[r]] == 'Prime_FULL' else 'TREX' for r in rid])
cal = lambda CC, tags: np.mean([CC[t].loc[rid, 'cal'].values for t in tags], 0)
def met(s, ix=None):
    ix = np.arange(len(y)) if ix is None else ix; yy, bb, ss, tt = y[ix], yb[ix], s[ix], tr[ix]
    a = {t: roc_auc_score(bb[tt == t], ss[tt == t]) for t in ('Prime', 'TREX')}
    o = dict(auc=roc_auc_score(bb, ss), r=pearsonr(yy, ss)[0], mae=np.abs(yy - ss).mean(), strat=sum(a[t] * (tt == t).sum() for t in a) / len(tt))
    for t in ('Prime', 'TREX'): o[f'{t}_auc'] = a[t]; o[f'{t}_r'] = pearsonr(yy[tt == t], ss[tt == t])[0]; o[f'{t}_mae'] = np.abs(yy[tt == t] - ss[tt == t]).mean()
    return o
S1 = {k: cal(C1, v) for k, v in M1.items()}; S3 = {k: cal(C3, v) for k, v in M3.items()}
up = np.unique(pat); idx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = []
while len(B) < 2000:
    ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
    if all(yb[ii][tr[ii] == t].any() and (~yb[ii][tr[ii] == t]).any() for t in ('Prime', 'TREX')): B.append(ii)
ci = lambda v: f'[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]'
L = ['# REV P1-1 v3 vs v1 (759 labelled visits, ci-DME %d)' % yb.sum(), '', '| Method | set | pooled AUROC | strat. AUROC | Prime AUROC | TREX AUROC | r | MAE | Prime MAE | TREX MAE |', '|---|---|---|---|---|---|---|---|---|---|']
for k in M1:
    for nm, S in (('v1', S1), ('v3', S3)):
        o = met(S[k]); L.append(f"| {k} | {nm} | {o['auc']:.3f} | {o['strat']:.3f} | {o['Prime_auc']:.3f} | {o['TREX_auc']:.3f} | {o['r']:.3f} | {o['mae']:.1f} | {o['Prime_mae']:.1f} | {o['TREX_mae']:.1f} |")
L += ['', '## v3 - v1, paired patient bootstrap 2000 seed 0', '', '| Method | dAUROC | dstrat | dr | dMAE |', '|---|---|---|---|---|']
for k in M1:
    d = [(lambda a, b: (a['auc'] - b['auc'], a['strat'] - b['strat'], a['r'] - b['r'], a['mae'] - b['mae']))(met(S3[k], ii), met(S1[k], ii)) for ii in B[:2000]]
    p = met(S3[k]); q = met(S1[k]); d = np.array(d)
    L.append(f"| {k} | {p['auc']-q['auc']:+.3f} {ci(d[:,0])} | {p['strat']-q['strat']:+.3f} {ci(d[:,1])} | {p['r']-q['r']:+.3f} {ci(d[:,2])} | {p['mae']-q['mae']:+.2f} {ci(d[:,3])} |")
L += ['', '## v3: FundusThick minus each method (same bootstrap)', '', '| Method | dAUROC | dstrat | dr | dMAE |', '|---|---|---|---|---|']
for k in M3:
    if k == 'FundusThick': continue
    d = np.array([(lambda a, b: (a['auc'] - b['auc'], a['strat'] - b['strat'], a['r'] - b['r'], a['mae'] - b['mae']))(met(S3['FundusThick'], ii), met(S3[k], ii)) for ii in B])
    p = met(S3['FundusThick']); q = met(S3[k])
    L.append(f"| {k} | {p['auc']-q['auc']:+.3f} {ci(d[:,0])} | {p['strat']-q['strat']:+.3f} {ci(d[:,1])} | {p['r']-q['r']:+.3f} {ci(d[:,2])} | {p['mae']-q['mae']:+.2f} {ci(d[:,3])} |")
out = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/REV_P1_V3.md'; open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
