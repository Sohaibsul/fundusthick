"""Paper 1 reviewer analyses (supervisor comments, 2026-10-28), out of fold, no training.
(1) Paired patient-cluster bootstrap (2000): differences and two-sided p for CST r, CST MAE and AUROC of the ensemble against each baseline
    (and against the Ebrahimi ensemble when its 15 seeds exist). (2) Number of patients behind the ci-DME visits.
(3) Referral policies at matched total OCT burden (referred visits + kept visits predicted positive): uncertainty U, distance of the CST to
    300 um, p(DME) closest to 0.5 (FundusThick+), and lowering the CST threshold. (4) AUROC ranking at 320 um.
Writes stage_a/results/REVIEW_P1.md and reports/paper_figs/paper1/fig_p1_burden.{pdf,png}."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__)); import eval_odf as E  # noqa: E402
V7 = E.V7; R = os.path.join(V7, 'stage_a', 'results'); FIG = os.path.join(V7, 'reports', 'paper_figs', 'paper1'); T = E.T; R2I = E.R2I


def ens_of(tags):
    C = [E.cst_oof(E.load(t)).set_index('rid') for t in tags]; rid = sorted(set.intersection(*[set(c.index) for c in C]))
    return pd.Series(np.mean([c.loc[rid, 'cal'].values for c in C], 0), index=rid)


def main():
    ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
    var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid')
    M = {'FundusThick ensemble': ens['cal'], 'FundusThick+': hyb['cal'], 'FundusThick single': E.cst_oof(E.load('odf_ebrtok')).set_index('rid')['cal'],
         'Ebrahimi single': E.cst_oof(E.load('odf_ebr')).set_index('rid')['cal'], 'DeepRT': E.cst_oof(E.load('odf_deeprt')).set_index('rid')['cal'],
         'FundusThick multi (single)': E.cst_oof(E.load('odf_ebrtok_multi')).set_index('rid')['cal'], 'FundusThick multi+bNLL+cw (single)': E.cst_oof(E.load('odf_ebrtok_multi_bnll_cw')).set_index('rid')['cal']}
    ebr_tags = ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]
    have = [t for t in ebr_tags if all(os.path.exists(os.path.join(R, 'odf', f'{t}_fold{k}.npz')) for k in range(5))]
    if len(have) >= 3: M[f'Ebrahimi ensemble ({len(have)})'] = ens_of(have)
    rid = sorted(set.intersection(*[set(v.index) for v in M.values()]) & set(var.index) & set(hyb.index))
    y = np.array([T['cst_label'][R2I[r]] for r in rid]); yb = (y >= 300).astype(int); pat = np.array([T['patient'][R2I[r]] for r in rid])
    S = {k: v.loc[rid].values for k, v in M.items()}; prob = {'FundusThick+': hyb.loc[rid, 'prob'].values, 'Varadarajan': var.loc[rid, 'p_cidme'].values}
    up = np.unique(pat); idx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
    def stats(a, b, sa, sb):
        def f(ii):
            yy = y[ii]; yyb = yb[ii]
            r = np.corrcoef(yy, a[ii])[0, 1] - np.corrcoef(yy, b[ii])[0, 1] if a is not None and b is not None else np.nan
            mae = np.abs(yy - a[ii]).mean() - np.abs(yy - b[ii]).mean() if a is not None and b is not None else np.nan
            auc = roc_auc_score(yyb, sa[ii]) - roc_auc_score(yyb, sb[ii]) if 0 < yyb.mean() < 1 else np.nan
            return [r, mae, auc]
        d0 = np.array(f(np.arange(len(y)))); D = np.array([f(ii) for ii in B]); q = np.nanpercentile(D, [2.5, 97.5], 0)
        p = [min(1.0, 2 * min(np.nanmean(D[:, j] <= 0), np.nanmean(D[:, j] >= 0))) for j in range(3)]; return d0, q, p
    L = ['# Paper 1: reviewer analyses', '', f'ci-DME: {yb.sum()} visits from {len(np.unique(pat[yb == 1]))} patients (of {len(up)} patients, {len(y)} visits)', '',
         '## Paired patient-cluster bootstrap (2000 resamples): ensemble minus comparator', '', '| Comparator | d CST r [95% CI], p | d CST MAE [95% CI], p | d AUROC [95% CI], p |', '|---|---|---|---|']
    a = S['FundusThick ensemble']
    for k in [x for x in S if x != 'FundusThick ensemble'] + ['Varadarajan']:
        b = S.get(k); sb = prob['Varadarajan'] if k == 'Varadarajan' else S[k]; d, q, p = stats(a, b, a, sb)
        L.append(f'| {k} | ' + ' | '.join('–' if np.isnan(d[j]) else f'{d[j]:+.3f} [{q[0, j]:+.3f}, {q[1, j]:+.3f}], p={p[j]:.3f}' for j in range(3)) + ' |')
    d, q, p = stats(None, None, prob['FundusThick+'], prob['Varadarajan']); L.append(f'| FundusThick+ vs Varadarajan (AUROC) | – | – | {d[2]:+.3f} [{q[0, 2]:+.3f}, {q[1, 2]:+.3f}], p={p[2]:.3f} |')
    L += ['', '## AUROC at the 320 um cut-off', ''] + [f'- {k}: {roc_auc_score((y >= 320).astype(int), v):.3f}' for k, v in list(S.items()) + [('Varadarajan', prob['Varadarajan'])]]
    # referral at matched OCT burden
    cst = S['FundusThick ensemble']; U = ens.loc[rid, 'sd'].values; ph = prob['FundusThick+']; n = len(y)
    def policy(order, thr=300):
        bur, sen = [], []
        for m in range(0, int(0.6 * n) + 1, max(1, n // 200)):
            ref = np.zeros(n, bool); ref[order[:m]] = True; pos = ~ref & (cst >= thr); burden = (ref | pos).mean(); det = ((ref | pos) & (yb == 1)).sum() / yb.sum()
            bur.append(burden); sen.append(det)
        return np.array(bur), np.array(sen)
    P = {'uncertainty U': policy(np.argsort(-U)), 'distance to 300 um': policy(np.argsort(np.abs(cst - 300))), 'FundusThick+ p closest to 0.5': policy(np.argsort(np.abs(ph - 0.5)))}
    th = np.linspace(330, 200, 60); P['lower CST threshold'] = (np.array([(cst >= t).mean() for t in th]), np.array([((cst >= t) & (yb == 1)).sum() / yb.sum() for t in th]))
    L += ['', '## Referral at matched total OCT burden (referred + kept predicted positive); system ci-DME sensitivity', '', '| Policy | burden 20% | burden 25% | burden 30% | burden 40% |', '|---|---|---|---|---|']
    for k, (bu, se) in P.items():
        o = np.argsort(bu); L.append(f'| {k} | ' + ' | '.join(f'{100 * np.interp(b, bu[o], se[o]):.1f}' for b in (0.2, 0.25, 0.3, 0.4)) + ' |')
    base = ((cst >= 300)).mean(); L.append(f'(no referral: burden {100 * base:.1f}%, sensitivity {100 * ((cst >= 300) & (yb == 1)).sum() / yb.sum():.1f}%)')
    open(os.path.join(R, 'REVIEW_P1.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False}); fig, ax = plt.subplots(figsize=(4.2, 3.0))
    sty = {'uncertainty U': ('#C8102E', '-'), 'distance to 300 um': ('#1F77B4', '--'), 'FundusThick+ p closest to 0.5': ('#7A0019', ':'), 'lower CST threshold': ('#7F7F7F', '-.')}
    for k, (bu, se) in P.items():
        o = np.argsort(bu); ax.plot(100 * bu[o], 100 * se[o], color=sty[k][0], ls=sty[k][1], lw=1.4, label=k)
    ax.set(xlabel='Total OCT burden (% of visits)', ylabel='System ci-DME sensitivity (%)', xlim=(10, 50), ylim=(70, 101), title='Referral policies at matched OCT burden'); ax.legend(frameon=False, fontsize=6.5, loc='lower right')
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'fig_p1_burden.{ext}'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
