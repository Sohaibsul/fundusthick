"""REV P1-6 (amendment 2026-12-24 15:10): nested selection among the 6 main-table models; candidate for fold k ranked by Pearson r on the
labelled visits of the other four folds (out-of-fold predictions)."""
import os, sys, numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; FT = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]
EBR = ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]
CAND = [('Ebrahimi, single', ['odf_ebr']), ('Ebrahimi, 15 seeds', EBR), ('FundusThick-Base', ['odf_ebrx']), ('FundusThick-OCT', ['odf_ebrtok']),
        ('FundusThick-Multi', ['odf_ebrtok_multi']), ('FundusThick (15)', FT)]
C = {t: E.cst_oof(E.load(t)).set_index('rid') for _, tags in CAND for t in tags}; lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = np.array([r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values())])
y = np.array([lab[r] for r in rid]); yb = y >= 300; fold = np.array([T['fold'][R2I[r]] for r in rid]); pat = np.array([T['patient'][R2I[r]] for r in rid])
trial = np.array(['Prime' if T['arm'][R2I[r]] == 'Prime_FULL' else 'TREX-DME' for r in rid])
S = {nm: np.mean([C[t].loc[rid, 'cal'].values for t in tags], 0) for nm, tags in CAND}
nest = np.zeros(len(rid)); L = ['# REV P1-6 nested selection (recomputed)', '', f'{len(rid)} labelled visits, {yb.sum()} ci-DME', '', '| Test fold | r of each candidate on the other 4 folds | chosen |', '|---|---|---|']
for k in sorted(np.unique(fold)):
    o = fold != k; sc = [round(pearsonr(y[o], S[nm][o])[0], 3) for nm, _ in CAND]; best = int(np.argmax(sc))   # argmax keeps the first (simpler) on ties
    nest[fold == k] = S[CAND[best][0]][fold == k]; L.append(f'| {k + 1} | ' + ', '.join(f'{nm} {s:.3f}' for (nm, _), s in zip(CAND, sc)) + f' | {CAND[best][0]} |')
def strat(s):
    a = [roc_auc_score(yb[trial == t], s[trial == t]) for t in ('Prime', 'TREX-DME')]; return a, np.average(a, weights=[(trial == t).sum() for t in ('Prime', 'TREX-DME')])
L += ['', '| Model | pooled AUROC | r | MAE | AUROC Prime | AUROC TREX-DME | trial-stratified AUROC |', '|---|---|---|---|---|---|---|']
for nm, s in [('Nested selection (recomputed)', nest), ('FundusThick (15)', S['FundusThick (15)'])]:
    a, st = strat(s); L.append(f'| {nm} | {roc_auc_score(yb, s):.3f} | {pearsonr(y, s)[0]:.3f} | {np.abs(y - s).mean():.1f} | {a[0]:.3f} | {a[1]:.3f} | {st:.3f} |')
open(f'{OUT}/REV_P1_NESTED.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
