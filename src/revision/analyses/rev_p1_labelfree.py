"""REV P1-2: label-free FundusThick = 3 plain Ebrahimi seeds (odf_ebr, no biomarker head) + the 12 token networks retrained with bm_w 0
(rev_tok_{f,zs,rfg,dinol}_nobm_s0-2, regenerated tokens, recipe otherwise unchanged). Compared with the thesis FundusThick (15) on the
759 labelled visits; per-network validation-fold calibration as in the paper; paired patient bootstrap (2000, seed 0)."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; FT = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]
TOKOLD = {'f': 'odf_ebrtok', 'zs': 'odf_ebrtok_zs', 'rfg': 'odf_ebrtok_rfg', 'dinol': 'odf_ebrtok_dinol'}
NEW = {k: [f'rev_tok_{k}_nobm_s{s}' for s in range(3)] for k in TOKOLD}; OLD = {k: [v + ('' if s == 0 else f'_s{s}') for s in range(3)] for k, v in TOKOLD.items()}
EBR3 = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2']; LF = EBR3 + sum(NEW.values(), [])
C = {t: E.cst_oof(E.load(t)).set_index('rid') for t in sorted(set(FT + LF))}
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values())]
y = np.array([lab[r] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid])
cal = lambda tags: np.mean([C[t].loc[rid, 'cal'].values for t in tags], 0)
def m(s): return roc_auc_score(yb, s), pearsonr(y, s)[0], np.abs(y - s).mean()
S = {'FundusThick (15), thesis': cal(FT), 'Label-free FundusThick (15)': cal(LF)}
L = ['# REV P1-2 label-free FundusThick', '', f'n = {len(rid)} labelled visits, ci-DME {yb.sum()}', '', '| Model | AUROC | r | MAE (um) |', '|---|---|---|---|']
for k, s in S.items(): a, r_, e = m(s); L.append(f'| {k} | {a:.3f} | {r_:.3f} | {e:.1f} |')
L += ['', '## per token type, 3-seed average: with biomarker head (thesis) vs without (label-free)', '', '| Token | AUROC with / without | r with / without | MAE with / without |', '|---|---|---|---|']
for k in TOKOLD:
    a0, r0, e0 = m(cal(OLD[k])); a1, r1, e1 = m(cal(NEW[k])); L.append(f'| {k} | {a0:.3f} / {a1:.3f} | {r0:.3f} / {r1:.3f} | {e0:.1f} / {e1:.1f} |')
up = np.unique(pat); idx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); D = []
s0, s1 = S['FundusThick (15), thesis'], S['Label-free FundusThick (15)']
for _ in range(2000):
    ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
    if yb[ii].all() or not yb[ii].any(): continue
    D.append((roc_auc_score(yb[ii], s1[ii]) - roc_auc_score(yb[ii], s0[ii]), pearsonr(y[ii], s1[ii])[0] - pearsonr(y[ii], s0[ii])[0], np.abs(y[ii] - s1[ii]).mean() - np.abs(y[ii] - s0[ii]).mean()))
D = np.array(D); q = lambda j: f'{np.mean(D[:, j]) if False else [m(s1)[j] - m(s0)[j]][0]:+.3f} [{np.percentile(D[:, j], 2.5):+.3f}, {np.percentile(D[:, j], 97.5):+.3f}]'
L += ['', '## label-free minus thesis (paired patient bootstrap 2000, seed 0)', '', f'AUROC {q(0)} | r {q(1)} | MAE {q(2)} um']
open(f'{OUT}/REV_P1_LABELFREE.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
