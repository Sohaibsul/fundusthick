"""Stage A Amendment 15 (2026-10-27): is the OCT-aligned encoder needed, and do other frozen foundation models help the ensemble?
Rows: ODF+ with tokens from OCTCube-IR (ours, fine-tuned / zero-shot), RETFound-Green and DINOv2-L (same U-Net, same training).
Ensemble rule (written before any result): candidates = ens3 (odf_ebr, odf_ebrtok, odf_ebrtok_zs), ens3 + rfg, ens3 + dinol, ens3 + both.
Validation score = mean over the 5 models' validation folds of Pearson r between the mean calibrated validation CST of the members and
the clinical CST (calibration a*x+b per member on its own validation fold, as cst_oof). The highest validation score wins; ens3 is kept on
ties. Test (out-of-fold) metrics for all candidates, paired patient bootstrap of the winner vs ens3, and Hybrid+ re-fitted with the
winner's extra members' map features if the winner is not ens3. Writes results/FM_SUMMARY.md."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import eval_odf as E, eval_odf_plus as P  # noqa: E402
T, R2I = E.T, E.R2I; OUT = os.path.join(E.V7, 'stage_a', 'results')


def val_cal(d):
    rule, _ = E.cst_rule(d); get = (lambda k: d['val']['cst'][k]) if rule == 'fovea' else (lambda k: E.cst_centre(d['val']['mu'][k])); out = []
    for k in range(5):
        vr, vc = d['val']['rid'][k], get(k); y = T['cst_label'][[R2I[r] for r in vr]]; ok = np.isfinite(y) & np.isfinite(vc) & (y >= 100) & (y <= 1200)
        a, b = np.polyfit(vc[ok], y[ok], 1); out.append(pd.Series(a * vc + b, index=vr))
    return out


def val_score(Ds):
    V = [val_cal(d) for d in Ds]; rs = []
    for k in range(5):
        vr = V[0][k].index; y = T['cst_label'][[R2I[r] for r in vr]]; ok = np.isfinite(y) & (y >= 100) & (y <= 1200)
        m = np.mean([v[k].loc[vr].values for v in V], 0); rs.append(np.corrcoef(m[ok], y[ok])[0, 1])
    return float(np.mean(rs))


def ens(Ds):
    c = [E.cst_oof(d).set_index('rid') for d in Ds]; rid = sorted(set.intersection(*[set(x.index) for x in c]))
    return E.cst_metrics(pd.DataFrame(dict(rid=rid, pred=np.mean([x.loc[rid, 'pred'].values for x in c], 0), cal=np.mean([x.loc[rid, 'cal'].values for x in c], 0),
                                           sd=np.mean([x.loc[rid, 'sd'].values for x in c], 0))))


def main():
    tags = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; D = {t: E.load(t) for t in tags}
    base = tags[:3]; C = {'ens3': base, 'ens3 + RETFound-Green': base + ['odf_ebrtok_rfg'], 'ens3 + DINOv2-L': base + ['odf_ebrtok_dinol'], 'ens5 (all)': tags}
    vs = {n: val_score([D[t] for t in m]) for n, m in C.items()}; win = max(vs, key=lambda n: (vs[n], n == 'ens3'))
    if vs[win] <= vs['ens3']: win = 'ens3'
    res = {n: ens([D[t] for t in m]) for n, m in C.items()}
    res['Hybrid+'] = E.cst_metrics(P.hybrid_plus(D['odf_ebrtok'], [P.map_feats(D['odf_ebrtok']), P.map_feats(D['odf_ebrtok_zs'])]))
    if win != 'ens3':
        res['Hybrid+ (with ' + win + ' members)'] = E.cst_metrics(P.hybrid_plus(D['odf_ebrtok'], [P.map_feats(D[t]) for t in C[win] if t != 'odf_ebr']))
    common = set.intersection(*[set(g.rid) for g in res.values()]); G = {}
    L = ['# Stage A Amendment 15: other frozen foundation models', '', '## Validation score of each ensemble (rule)', '']
    L += [f'- {n}: val r {v:.4f}' for n, v in vs.items()] + [f'- **winner: {win}**', '', f'## Test (out-of-fold), {len(common)} labelled visits', '',
          '| Model | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] |', '|---|---|---|---|']
    for n, g in res.items():
        g = g[g.rid.isin(common)].sort_values('rid').reset_index(drop=True); G[n] = g; up = n.startswith('Hybrid')
        v = E.mets(g, up); b = E.boot(g, lambda x: E.mets(x, up)); lo, hi = np.nanpercentile(b, [2.5, 97.5], 0)
        L.append(f'| {n} | {v[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {v[1]:.1f} | {v[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}] |')
    L += ['', 'Paired differences (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC']
    pairs = [(n, 'ens3') for n in C if n != 'ens3'] + ([('Hybrid+ (with ' + win + ' members)', 'Hybrid+')] if win != 'ens3' else [])
    for a, b_ in pairs:
        ga, gb = G[a], G[b_]; ua, ub = a.startswith('Hybrid'), b_.startswith('Hybrid'); dd = E.boot(ga, lambda x: E.mets(ga.loc[x.index], ua) - E.mets(gb.loc[x.index], ub))
        dv = E.mets(ga, ua) - E.mets(gb, ub); q = np.nanpercentile(dd, [2.5, 97.5], 0)
        L.append(f'- {a} vs {b_}: r {dv[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}] | MAE {dv[1]:+.1f} [{q[0, 1]:+.1f}, {q[1, 1]:+.1f}] | AUROC {dv[2]:+.3f} [{q[0, 2]:+.3f}, {q[1, 2]:+.3f}]')
    open(os.path.join(OUT, 'FM_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
