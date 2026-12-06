"""Stage A Amendment 24 (2026-10-28, analysis only, no training, no model choice): is the ODF+ ensemble uncertainty useful?
Uncertainty per visit (fixed before looking): U = sqrt(mean over members of the predicted central sd^2 (aleatoric, NLL head; members
without an sd contribute 0) + variance over members of the calibrated CST (epistemic)). Out-of-fold, 759 labelled visits, ens5 members.
Reports: Spearman rho(U, |CST error|) with patient bootstrap CI; CST r / MAE / ci-DME AUROC when only the most certain 90 / 80 / 70 %
of visits are kept (the rest referred to OCT), vs keeping all. Writes results/UNCERT_SUMMARY.md."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E  # noqa: E402
OUT = os.path.join(E.V7, 'stage_a', 'results'); TAGS = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']


def main():
    C = [E.cst_oof(E.load(t)).set_index('rid') for t in TAGS]; rid = sorted(set.intersection(*[set(c.index) for c in C]))
    cal = np.stack([c.loc[rid, 'cal'].values for c in C]); sd = np.stack([np.nan_to_num(c.loc[rid, 'sd'].values) for c in C])
    U = np.sqrt((sd ** 2).mean(0) + cal.var(0)); df = pd.DataFrame(dict(rid=rid, pred=cal.mean(0), cal=cal.mean(0), sd=U))
    g = E.cst_metrics(df).reset_index(drop=True); g = g.merge(df[['rid', 'sd']].rename(columns={'sd': 'U'}), on='rid')
    err = np.abs(g.y - g.cal); rho = spearmanr(g.U, err)[0]
    br = E.boot(g, lambda x: np.array([spearmanr(x.U, np.abs(x.y - x.cal))[0], 0, 0, 0, 0])); lo, hi = np.nanpercentile(br[:, 0], [2.5, 97.5])
    L = ['# Stage A Amendment 24: does the ensemble uncertainty flag unreliable visits? (analysis only)', '',
         f'{len(g)} labelled visits, ens5 members. Spearman rho(U, |CST error|) = **{rho:.3f}** [95% CI {lo:.3f}, {hi:.3f}]', '',
         '| Visits kept (most certain) | n | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] | Sens / Spec (%) |', '|---|---|---|---|---|---|']
    for cov in (1.0, 0.9, 0.8, 0.7):
        k = g.sort_values('U').iloc[:int(round(cov * len(g)))].reset_index(drop=True); v = E.mets(k); b = E.boot(k, E.mets); q = np.nanpercentile(b, [2.5, 97.5], 0)
        L.append(f'| {cov:.0%} | {len(k)} | {v[0]:.3f} [{q[0, 0]:.3f}, {q[1, 0]:.3f}] | {v[1]:.1f} | {v[2]:.3f} [{q[0, 2]:.3f}, {q[1, 2]:.3f}] | {100 * v[3]:.1f} / {100 * v[4]:.1f} |')
    g['dme'] = g.y >= 300; g['pdme'] = g.cal >= 300; g = g.sort_values('U')
    L += ['', 'As a referral system (uncertain visits go to OCT, which finds their DME):', '',
          '| Visits kept | Referred | DME among referred | System ci-DME sensitivity | Missed DME | Specificity among kept |', '|---|---|---|---|---|---|',
          f'| 100% | 0 | – | {100 * (g.dme & g.pdme).sum() / g.dme.sum():.1f}% | {(g.dme & ~g.pdme).sum()} | {100 * (~g.dme & ~g.pdme).sum() / (~g.dme).sum():.1f}% |']
    for cov in (0.9, 0.8, 0.7):
        n = int(round(cov * len(g))); k, r = g.iloc[:n], g.iloc[n:]
        L.append(f'| {cov:.0%} | {len(r)} | {r.dme.sum()} ({100 * r.dme.mean():.0f}% vs {100 * g.dme.mean():.0f}% overall) | {100 * ((k.dme & k.pdme).sum() + r.dme.sum()) / g.dme.sum():.1f}% | {(k.dme & ~k.pdme).sum()} | {100 * (~k.dme & ~k.pdme).sum() / max((~k.dme).sum(), 1):.1f}% |')
    open(os.path.join(OUT, 'UNCERT_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
