"""Stage A Amendment 13 (2026-10-27): two checks of the DME result, no training (saved out-of-fold predictions only).
(1) Robustness to the DME threshold: CST >= 300 (headline), 305 and 320 um (DRCR.net Spectralis cut-offs, women / men).
    Score = calibrated CST of each model (Hybrid rows: their ridge CST); AUROC, and sensitivity / specificity at the same cut-off.
(2) Expert (doctor) edema label: a visit is "edema" if a grader marked DRT/ME on any of its B-scans ("edema or fluid": DRT/ME or IRF),
    visits with expert B-scan labels only. Scores: ODF+ ensemble calibrated CST (all such visits) and, where a clinical CST exists, also
    Hybrid+ and the clinical Spectralis CST itself (how well the machine number matches the graders). AUROC with patient bootstrap CI.
Writes results/DME_CHECKS.md."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E  # noqa: E402
T, R2I = E.T, E.R2I; OUT = os.path.join(E.V7, 'stage_a', 'results')
BN = list(T['bm_names']); IDRT, IIRF = BN.index('DRT/ME'), BN.index('Fluid (IRF)')


def boot_auc(y, s, pat, n=1000, seed=0):
    rng = np.random.default_rng(seed); ps = np.unique(pat); by = {p: np.nonzero(pat == p)[0] for p in ps}; out = []
    for _ in range(n):
        ix = np.concatenate([by[p] for p in rng.choice(ps, len(ps))])
        if 0 < y[ix].mean() < 1: out.append(roc_auc_score(y[ix], s[ix]))
    return np.percentile(out, [2.5, 97.5])


def main():
    oof = pd.read_csv(os.path.join(OUT, 'odf_plus_oof.csv')); L = ['# Stage A Amendment 13: DME threshold robustness and expert edema labels', '']
    L += ['## (1) DME threshold: 300 (headline), 305, 320 um (759 visits with clinical CST)', '',
          '| Model | ' + ' | '.join(f'AUROC @{t}' for t in (300, 305, 320)) + ' | ' + ' | '.join(f'Sens / Spec @{t}' for t in (300, 305, 320)) + ' |', '|---' * 7 + '|']
    for m, g in oof.groupby('model', sort=False):
        y, s = g.y.values, g.cal.values; row = []
        for t in (300, 305, 320): row.append(f'{roc_auc_score(y >= t, s):.3f}')
        for t in (300, 305, 320):
            yb, pb = y >= t, s >= t; row.append(f'{100 * (pb & yb).sum() / yb.sum():.1f} / {100 * (~pb & ~yb).sum() / (~yb).sum():.1f}')
        L.append(f'| {m} | ' + ' | '.join(row) + ' |')
    L.append('')
    L.append('DME prevalence: ' + ', '.join(f'{t} um {int((oof[oof.model == oof.model.iloc[0]].y >= t).sum())}' for t in (300, 305, 320)) + ' of 759 visits.')
    # (2) expert labels
    bm = T['bm']; lab = (bm >= 0).any((1, 2)); edema = (bm[:, :, IDRT] == 1).any(1); fluid = (bm[:, :, IIRF] == 1).any(1)
    D = {t: E.load(t) for t in ('odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs')}; c = [E.cst_oof(d).set_index('rid') for d in D.values()]
    rid_all = sorted(set.intersection(*[set(x.index) for x in c])); ens = pd.Series(np.mean([x.loc[rid_all, 'cal'].values for x in c], 0), index=rid_all)
    ix = np.array([i for i, r in enumerate(T['rid']) if lab[i] and r in ens.index]); pat = T['patient'][ix]
    L += ['', f'## (2) Expert (grader) edema labels on OCT B-scans: {len(ix)} visits, {len(np.unique(pat))} patients', '',
          '| Reference label | Positive visits | Score | AUROC [95% CI] |', '|---|---|---|---|']
    for name, y_ in (('DRT/ME marked (edema)', edema), ('DRT/ME or IRF marked (edema or fluid)', edema | fluid)):
        y = y_[ix].astype(int); s = ens.loc[T['rid'][ix]].values; lo, hi = boot_auc(y, s, pat)
        L.append(f'| {name} | {y.sum()} / {len(y)} | ODF+ ensemble CST (fundus only) | {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}] |')
        hp = oof[oof.model == 'Hybrid+'].set_index('rid'); jx = np.array([i for i in ix if T['rid'][i] in hp.index])
        if len(jx) > 20 and 0 < y_[jx].mean() < 1:
            yy = y_[jx].astype(int); pj = T['patient'][jx]
            for sname, sv in (('ODF+ ensemble CST (fundus only)', ens.loc[T['rid'][jx]].values), ('Hybrid+ DME probability (fundus only)', hp.loc[T['rid'][jx], 'prob'].values),
                              ('Clinical Spectralis CST (OCT machine)', T['cst_label'][jx])):
                lo, hi = boot_auc(yy, sv, pj); L.append(f'| {name}, visits with clinical CST | {yy.sum()} / {len(yy)} | {sname} | {roc_auc_score(yy, sv):.3f} [{lo:.3f}, {hi:.3f}] |')
    open(os.path.join(OUT, 'DME_CHECKS.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
