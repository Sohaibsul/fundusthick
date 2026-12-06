"""Stage A Amendment 8 (2026-10-27): no-training improvements from saved out-of-fold outputs.
  * ODF+ ens3 = mean calibrated CST of odf_ebr, odf_ebrtok, odf_ebrtok_zs
  * Hybrid+ = Hybrid [Stage A emb, odf_ebrtok CST x 20] + (x 5) ring means (r 3/9/18), central SD, 9 biomarker probabilities of
    odf_ebrtok and odf_ebrtok_zs
Same metrics and patient-cluster bootstrap as eval_odf.py. Writes results/ODF_PLUS_SUMMARY.md and results/odf_plus_oof.csv."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E  # noqa: E402
T, R2I, V6 = E.T, E.R2I, E.V6
OUT = os.path.join(E.V7, 'stage_a', 'results')


def map_feats(d):
    """OOF test features per visit: ring means of the predicted map, central SD, 9 volume biomarker probabilities."""
    G = 56; yy, xx = np.mgrid[0:G, 0:G]; rr = np.hypot(yy - G // 2, xx - G // 2); rows = []
    for k in range(5):
        mu = d['test']['mu'][k].astype(np.float32); f = [mu[:, rr <= r].mean(1) for r in (3, 9, 18)]
        f.append(E.central_sd(d['test']['sd'][k])); f += list(d['test']['bv'][k].astype(np.float32).T)
        rows.append(pd.DataFrame(np.column_stack(f), index=d['test']['rid'][k]))
    return pd.concat(rows)


def hybrid_plus(d_tok, extra):
    sys.path.insert(0, os.path.join(V6, 'stage_c', 'code')); import ir_to_oct as io
    m, I, _ = io.emb('a2_test_fold{k}_emb.npz'); o = E.cst_oof(d_tok).set_index('rid')
    ix = [i for i, r in enumerate(T['rid']) if np.isfinite(T['cst_label'][i]) and 100 <= T['cst_label'][i] <= 1200 and r in m and r in o.index
          and all(r in x.index for x in extra)]
    rid = T['rid'][ix]; z = (o.loc[rid, 'pred'].values - 280) / 60
    F = np.column_stack([x.loc[rid].values for x in extra]); F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    X = np.column_stack([I[[m[r] for r in rid]], np.repeat(z[:, None], 20, 1), np.repeat(F, 5, 1)])
    y = T['cst_label'][ix]; f = T['fold'][ix]; p = T['patient'][ix]
    return pd.DataFrame(dict(rid=rid, pred=io.cv_pred(X, y, f, p, False), cal=0.0, sd=np.nan, prob=io.cv_pred(X, (y >= 300).astype(int), f, p, True))).assign(cal=lambda x: x.pred)


def main():
    TOK = os.environ.get('TOK_TAG', 'odf_ebrtok')   # Amendment 12: odf_ebrlora if it wins on validation
    D = {t: E.load(t) for t in ('odf_ebr', TOK, 'odf_ebrtok_zs')}; res = {}
    for t, d in D.items(): res[t] = E.cst_metrics(E.cst_oof(d))
    c = [E.cst_oof(d).set_index('rid') for d in D.values()]; rid = sorted(set.intersection(*[set(x.index) for x in c]))
    ens = pd.DataFrame(dict(rid=rid, pred=np.mean([x.loc[rid, 'pred'].values for x in c], 0), cal=np.mean([x.loc[rid, 'cal'].values for x in c], 0),
                            sd=np.mean([x.loc[rid, 'sd'].values for x in c], 0)))
    res['ODF+ ens3'] = E.cst_metrics(ens)
    res['Hybrid'] = E.cst_metrics(E.hybrid(TOK, D[TOK]))
    res['Hybrid+'] = E.cst_metrics(hybrid_plus(D[TOK], [map_feats(D[TOK]), map_feats(D['odf_ebrtok_zs'])]))
    common = set.intersection(*[set(g.rid) for g in res.values()]); G = {}
    L = ['# Stage A Amendment 8: no-training improvements (OOF, 5 patient folds)', '', f'{len(common)} labelled visits common to all rows', '',
         '| Model | CST r | CST MAE (um) | ci-DME AUROC | sens @300 | spec @300 |', '|---|---|---|---|---|---|']
    for t, g in res.items():
        g = g[g.rid.isin(common)].sort_values('rid').reset_index(drop=True); G[t] = g; up = t.startswith('Hybrid')
        v = E.mets(g, up); b = E.boot(g, lambda x: E.mets(x, up)); lo, hi = np.nanpercentile(b, [2.5, 97.5], 0)
        L.append(f'| {t} | {v[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {v[1]:.1f} | {v[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}] | {100 * v[3]:.1f} | {100 * v[4]:.1f} |')
    L += ['', 'Paired differences (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC']
    for a, b_ in (('ODF+ ens3', TOK), ('ODF+ ens3', 'odf_ebr'), ('Hybrid+', 'Hybrid'), ('Hybrid+', 'odf_ebr')):
        ga, gb = G[a], G[b_]; ua, ub = a.startswith('Hybrid'), b_.startswith('Hybrid'); pats = ga.pat.unique()
        by = {p: np.nonzero(ga.pat.values == p)[0] for p in pats}; rng = np.random.default_rng(0); dd = []
        for _ in range(1000):
            ix = np.concatenate([by[p] for p in rng.choice(pats, len(pats))]); dd.append(E.mets(ga.iloc[ix], ua) - E.mets(gb.iloc[ix], ub))
        dd = np.array(dd); dv = E.mets(ga, ua) - E.mets(gb, ub); q = np.nanpercentile(dd, [2.5, 97.5], 0)
        L.append(f'- {a} vs {b_}: r {dv[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}] | MAE {dv[1]:+.1f} [{q[0, 1]:+.1f}, {q[1, 1]:+.1f}] | AUROC {dv[2]:+.3f} [{q[0, 2]:+.3f}, {q[1, 2]:+.3f}]')
    open(os.path.join(OUT, 'ODF_PLUS_SUMMARY.md' if TOK == 'odf_ebrtok' else f'ODF_PLUS_SUMMARY_{TOK}.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    pd.concat([g.assign(model=t) for t, g in G.items()]).to_csv(os.path.join(OUT, 'odf_plus_oof.csv' if TOK == 'odf_ebrtok' else f'odf_plus_oof_{TOK}.csv'), index=False)


if __name__ == '__main__':
    main()
