"""Amendment 14: literature baselines re-run on OLIVES (same 5 patient folds), compared with our Stage A models.
Varadarajan 2020 (Inception-v3 ci-DME classifier): AUROC vs clinical ci-DME (CST >= 300 um, 759 visits) and vs the graders' edema label,
paired patient bootstrap against ODF+ ensemble (calibrated CST) and Hybrid+ (DME probability). Holmberg 2020 (DeepRT) is scored by
eval_odf.py like every ODF model (tag odf_deeprt). Writes results/BASELINES.md."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E  # noqa: E402
T = E.T; OUT = os.path.join(E.V7, 'stage_a', 'results')


def paired(y, a, b, pat, n=1000, seed=0):
    rng = np.random.default_rng(seed); ps = np.unique(pat); by = {p: np.nonzero(pat == p)[0] for p in ps}; d = []
    for _ in range(n):
        ix = np.concatenate([by[p] for p in rng.choice(ps, len(ps))])
        if 0 < y[ix].mean() < 1: d.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5])


def main():
    v = pd.read_csv(os.path.join(OUT, 'odf', 'varadarajan_oof.csv')).set_index('rid'); oof = pd.read_csv(os.path.join(OUT, 'odf_plus_oof.csv'))
    hp = oof[oof.model == 'Hybrid+'].set_index('rid'); en = oof[oof.model == 'ODF+ ens3'].set_index('rid')
    rid = sorted(set(v.index) & set(hp.index) & set(en.index)); I = np.array([E.R2I[r] for r in rid]); y = (T['cst_label'][I] >= 300).astype(int); pat = T['patient'][I]
    sv, sh, se = v.loc[rid, 'p_cidme'].values, hp.loc[rid, 'prob'].values, en.loc[rid, 'cal'].values
    L = ['# Literature baselines on OLIVES (Amendment 14)', '', f'## ci-DME (clinical CST >= 300 um): {len(rid)} visits, {y.sum()} ci-DME', '',
         '| Model | Uses clinical DME labels in training? | AUROC |', '|---|---|---|',
         f'| Varadarajan 2020 (Inception-v3 classifier, re-implemented) | yes | {roc_auc_score(y, sv):.3f} |',
         f'| ODF+ ensemble (ours, calibrated CST) | no (calibration only) | {roc_auc_score(y, se):.3f} |',
         f'| Hybrid+ (ours, DME probability) | yes | {roc_auc_score(y, sh):.3f} |', '']
    for nm, s in (('Hybrid+', sh), ('ODF+ ensemble', se)):
        d, ci = paired(y, s, sv, pat); L.append(f'- {nm} vs Varadarajan: AUROC {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    bm = T['bm']; BN = list(T['bm_names']); lab = (bm >= 0).any((1, 2)); ed = (bm[:, :, BN.index('DRT/ME')] == 1).any(1)
    r2 = [r for r in rid if lab[E.R2I[r]]]; J = np.array([E.R2I[r] for r in r2]); ye = ed[J].astype(int); pj = T['patient'][J]
    L += ['', f"## Graders' edema label (DRT/ME on any B-scan): {len(r2)} visits, {ye.sum()} edema", '', '| Model | AUROC |', '|---|---|']
    for nm, s in (('Varadarajan 2020', v.loc[r2, 'p_cidme'].values), ('ODF+ ensemble', en.loc[r2, 'cal'].values), ('Hybrid+', hp.loc[r2, 'prob'].values)):
        L.append(f'| {nm} | {roc_auc_score(ye, s):.3f} |')
    d, ci = paired(ye, hp.loc[r2, 'prob'].values, v.loc[r2, 'p_cidme'].values, pj); L.append(f'- Hybrid+ vs Varadarajan: AUROC {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    open(os.path.join(OUT, 'BASELINES.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
