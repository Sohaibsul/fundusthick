"""Stage A Amendment 20 (2026-10-28): seed ensembles. ens5 = the Amendment-15 winner (odf_ebr, odf_ebrtok, odf_ebrtok_zs, odf_ebrtok_rfg,
odf_ebrtok_dinol, seed 0). ens15 = the same five members trained with seeds 0, 1 and 2 (tags <member>_s1 / _s2, identical recipe).
Rule (written before any result): ens15 replaces ens5 only if its validation score (eval_fm.val_score: mean over folds of Pearson r of the
member-mean calibrated validation CST) is higher than ens5's. Test (out-of-fold) metrics for both, paired patient bootstrap, and Hybrid+
re-fitted with the token members of the winner. Writes results/SEEDS_SUMMARY.md."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E, eval_odf_plus as P, eval_fm as FM  # noqa: E402
OUT = os.path.join(E.V7, 'stage_a', 'results')
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']


def main():
    C = {'ens5 (seed 0)': BASE, 'ens15 (seeds 0-2)': BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]}
    D = {t: E.load(t) for m in C.values() for t in m}
    vs = {n: FM.val_score([D[t] for t in m]) for n, m in C.items()}; win = 'ens15 (seeds 0-2)' if vs['ens15 (seeds 0-2)'] > vs['ens5 (seed 0)'] else 'ens5 (seed 0)'
    res = {n: FM.ens([D[t] for t in m]) for n, m in C.items()}
    for n, m in C.items():
        res['Hybrid+ (' + n + ')'] = E.cst_metrics(P.hybrid_plus(D['odf_ebrtok'], [P.map_feats(D[t]) for t in m if not t.startswith('odf_ebr_') and t != 'odf_ebr']))
    common = set.intersection(*[set(g.rid) for g in res.values()]); G = {}
    L = ['# Stage A Amendment 20: seed ensembles', '', '## Validation score (rule)', ''] + [f'- {n}: val r {v:.4f}' for n, v in vs.items()] + [f'- **winner: {win}**', '',
         f'## Test (out-of-fold), {len(common)} labelled visits', '', '| Model | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] |', '|---|---|---|---|']
    for n, g in res.items():
        g = g[g.rid.isin(common)].sort_values('rid').reset_index(drop=True); G[n] = g; up = n.startswith('Hybrid')
        v = E.mets(g, up); b = E.boot(g, lambda x: E.mets(x, up)); lo, hi = np.nanpercentile(b, [2.5, 97.5], 0)
        L.append(f'| {n} | {v[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {v[1]:.1f} | {v[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}] |')
    L += ['', 'Paired differences ens15 - ens5 (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC']
    for a, b_ in (('ens15 (seeds 0-2)', 'ens5 (seed 0)'), ('Hybrid+ (ens15 (seeds 0-2))', 'Hybrid+ (ens5 (seed 0))')):
        ga, gb = G[a], G[b_]; up = a.startswith('Hybrid'); dd = E.boot(ga, lambda x: E.mets(ga.loc[x.index], up) - E.mets(gb.loc[x.index], up))
        dv = E.mets(ga, up) - E.mets(gb, up); q = np.nanpercentile(dd, [2.5, 97.5], 0)
        L.append(f'- {a} vs {b_}: r {dv[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}] | MAE {dv[1]:+.1f} [{q[0, 1]:+.1f}, {q[1, 1]:+.1f}] | AUROC {dv[2]:+.3f} [{q[0, 2]:+.3f}, {q[1, 2]:+.3f}]')
    open(os.path.join(OUT, 'SEEDS_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
