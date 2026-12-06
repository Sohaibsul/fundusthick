"""Stage A v8 evaluation (2026-10-22): pooled out-of-fold results of ODF variants and baselines on OLIVES (5 patient folds).
  * thickness map MAE (um) vs the OCT-derived map inside the cube box, all test visits (cf. Ebrahimi et al. 2026: 30.4 um, NIR U-Net)
  * clinical CST (759 labelled visits, never used in training): Pearson r, MAE after a linear calibration fitted on the VALIDATION
    fold of each model (no test information), ci-DME (CST >= 300 um) AUROC, sensitivity / specificity at 300 um
    (cf. Ebrahimi 2026: AUROC 0.869, sens 69.1 %, spec 88.7 %)
  * uncertainty: rank correlation of the predicted SD with the absolute CST error; ci-DME AUROC on the 80 % most certain visits
  * OCT biomarkers (185 labelled TREX DME volumes): B-scan-level and volume-level AUROC per biomarker, mean
  * baseline 'ridge(Stage A emb)' = previous Stage A result (pooled embedding + ridge / logistic, v6 ir_to_oct.py protocol)
Patient-cluster bootstrap (1000) CIs and paired differences. usage: eval_odf.py tag1 tag2 ... [--ref tag] -> results/ODF_SUMMARY.md"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; RD = os.path.join(V7, 'stage_a', 'results', 'odf')
T = np.load(os.path.join(V7, 'cache', 'odf_targets.npz'), allow_pickle=True); R2I = {r: i for i, r in enumerate(T['rid'])}
BM_NAMES = list(T['bm_names'])


def load(tag):
    parts = [np.load(os.path.join(RD, f'{tag}_fold{k}.npz'), allow_pickle=True) for k in range(5)]; d = {}
    for s in ('val', 'test'):
        d[s] = {kk: [p[f'{s}_{kk}'] for p in parts] for kk in ('rid', 'mu', 'sd', 'bp', 'bv', 'cst')}
    d['bm_use'] = parts[0]['bm_use']; return d


def central_sd(sd):
    c = sd.shape[-1] // 2; return sd[:, c - 4:c + 5, c - 4:c + 5].astype(np.float32).mean((1, 2))


def cst_centre(mu, r=3):
    G = mu.shape[-1]; yy, xx = np.mgrid[0:G, 0:G]; disc = np.hypot(yy - G // 2, xx - G // 2) <= r; return mu.astype(np.float32)[:, disc].mean(1)


def cst_rule(d):
    """CST read-out rule chosen on the VALIDATION folds (labelled visits, mean r over the 5 models): 'fovea' (thinnest point of the
    predicted map, pre-set in train_odf.py) or 'centre' (1 mm disc at the cube centre = Spectralis fixation)."""
    sc = {'fovea': [], 'centre': []}
    for k in range(5):
        vr = d['val']['rid'][k]; y = T['cst_label'][[R2I[r] for r in vr]]; ok = np.isfinite(y) & (y >= 100) & (y <= 1200)
        for nm, v in (('fovea', d['val']['cst'][k]), ('centre', cst_centre(d['val']['mu'][k]))):
            sc[nm].append(np.corrcoef(v[ok], y[ok])[0, 1] if ok.sum() > 10 else np.nan)
    return max(sc, key=lambda k: np.nanmean(sc[k])), {k: float(np.nanmean(v)) for k, v in sc.items()}


def cst_oof(d):
    """calibrated test CST per fold: label = a * pred + b fitted on that model's validation fold (labelled visits)."""
    rule, _ = cst_rule(d); get = (lambda s, k: d[s]['cst'][k]) if rule == 'fovea' else (lambda s, k: cst_centre(d[s]['mu'][k]))
    rid, pred, cal, sd = [], [], [], []
    for k in range(5):
        vr, vc = d['val']['rid'][k], get('val', k); y = T['cst_label'][[R2I[r] for r in vr]]; ok = np.isfinite(y) & np.isfinite(vc)
        a, b = np.polyfit(vc[ok], y[ok], 1) if ok.sum() > 10 else (1.0, 0.0)
        rid.append(d['test']['rid'][k]); pred.append(get('test', k)); cal.append(a * get('test', k) + b); sd.append(central_sd(d['test']['sd'][k]))
    return pd.DataFrame(dict(rid=np.concatenate(rid), pred=np.concatenate(pred), cal=np.concatenate(cal), sd=np.concatenate(sd)))


def hybrid(tag, d):
    """ridge / logistic on [Stage A embedding, ODF CST read-out] with the v6 protocol (ODF values are out-of-fold for every visit)."""
    sys.path.insert(0, os.path.join(V6, 'stage_c', 'code')); import ir_to_oct as io
    m, I, _ = io.emb('a2_test_fold{k}_emb.npz'); o = cst_oof(d).set_index('rid')
    ix = [i for i, r in enumerate(T['rid']) if np.isfinite(T['cst_label'][i]) and 100 <= T['cst_label'][i] <= 1200 and r in m and r in o.index]
    rid = T['rid'][ix]; z = (o.loc[rid, 'pred'].values - 280) / 60; X = np.column_stack([I[[m[r] for r in rid]], np.repeat(z[:, None], 20, 1)])
    y = T['cst_label'][ix]; f = T['fold'][ix]; p = T['patient'][ix]
    return pd.DataFrame(dict(rid=rid, pred=io.cv_pred(X, y, f, p, False), cal=0.0, sd=np.nan, prob=io.cv_pred(X, (y >= 300).astype(int), f, p, True))).assign(cal=lambda x: x.pred)


def ridge_baseline():
    sys.path.insert(0, os.path.join(V6, 'stage_c', 'code')); import ir_to_oct as io
    m, I, _ = io.emb('a2_test_fold{k}_emb.npz'); ix = [i for i, r in enumerate(T['rid']) if np.isfinite(T['cst_label'][i]) and 100 <= T['cst_label'][i] <= 1200 and r in m]
    rid = T['rid'][ix]; X = I[[m[r] for r in rid]]; y = T['cst_label'][ix]; folds = T['fold'][ix]; pats = T['patient'][ix]
    p = io.cv_pred(X, y, folds, pats, False); pb = io.cv_pred(X, (y >= 300).astype(int), folds, pats, True)
    return pd.DataFrame(dict(rid=rid, pred=p, cal=p, sd=np.nan, prob=pb))


def cst_metrics(df):
    y = T['cst_label'][[R2I[r] for r in df.rid]]; ok = np.isfinite(y) & (y >= 100) & (y <= 1200) & np.isfinite(df.cal.values); df = df[ok].copy(); df['y'] = y[ok]
    df['pat'] = T['patient'][[R2I[r] for r in df.rid]]; return df


def mets(g, use_prob=False):
    s = g.prob.values if use_prob and 'prob' in g else g.cal.values; yb = g.y.values >= 300
    pr = g.cal.values >= 300; r = pearsonr(g.y, g.cal)[0]; mae = float(np.mean(np.abs(g.y - g.cal)))
    auc = roc_auc_score(yb, s) if 0 < yb.mean() < 1 else np.nan
    sens = float((pr & yb).sum() / max(yb.sum(), 1)); spec = float((~pr & ~yb).sum() / max((~yb).sum(), 1)); return np.array([r, mae, auc, sens, spec])


def boot(g, f, n=1000, seed=0):
    pats = g.pat.unique(); by = {p: np.nonzero(g.pat.values == p)[0] for p in pats}; rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        ix = np.concatenate([by[p] for p in rng.choice(pats, len(pats))]); out.append(f(g.iloc[ix]))
    return np.array(out)


def main():
    tags = [t for t in sys.argv[1:] if not t.startswith('--')]; ref = tags[0]
    L = ['# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)', '']
    res = {}; base = cst_metrics(ridge_baseline()); res['ridge(Stage A emb)'] = base
    rules = {}
    for t in tags:
        d = load(t); res[t] = cst_metrics(cst_oof(d)); res[t + '__d'] = d; rules[t] = cst_rule(d)
    hyb = [t for t in tags if (t.startswith('odf_f') and 'l1' not in t) or t == 'odf_ebrtok']   # + Amendment-3 headline
    for t in hyb: res[f'ridge(Stage A emb + {t} CST)'] = cst_metrics(hybrid(t, res[t + '__d']))
    common = set(base.rid)
    for t in tags: common &= set(res[t].rid)
    L += ['CST read-out rule chosen on validation folds: ' + '; '.join(f'{t}: {r[0]} (val r ' + ', '.join(f'{k} {v:.3f}' for k, v in r[1].items()) + ')' for t, r in rules.items()), '']
    L += [f'Clinical CST: {len(common)} labelled visits common to all rows ({len(set(T["patient"][[R2I[r] for r in common]]))} patients); CST >= 300 um: '
          f'{np.mean(T["cst_label"][[R2I[r] for r in common]] >= 300):.2f}', '',
          '| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |', '|---|---|---|---|---|---|---|---|---|']
    order = ['ridge(Stage A emb)'] + tags + [f'ridge(Stage A emb + {t} CST)' for t in hyb]; G = {}
    for t in order:
        g = res[t][res[t].rid.isin(common)].sort_values('rid').reset_index(drop=True); G[t] = g; up = t.startswith('ridge(')
        m = mets(g, up); ci = boot(g, lambda x: mets(x, up)); lo, hi = np.percentile(ci, 2.5, 0), np.percentile(ci, 97.5, 0)
        if up: mm, rho, a80 = 'n/a', 'n/a', 'n/a'
        else:
            d = res[t + '__d']; errs = []
            for k in range(5):
                ix = [R2I[r] for r in d['test']['rid'][k]]; y = T['thick_fixed'][ix].astype(np.float32); mu = d['test']['mu'][k].astype(np.float32); ok = np.isfinite(y); errs.append(np.abs(mu - np.nan_to_num(y))[ok])
            mm = f'{np.concatenate(errs).mean():.1f}'; rho = f'{spearmanr(g.sd, np.abs(g.cal - g.y))[0]:.2f}'
            keep = g.sd <= np.percentile(g.sd, 80); a80 = f'{roc_auc_score(g.y[keep] >= 300, g.cal[keep]):.3f}'
        L.append(f'| {t} | {mm} | {m[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | {m[1]:.1f} [{lo[1]:.1f}, {hi[1]:.1f}] | {m[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}] | {100 * m[3]:.1f} | {100 * m[4]:.1f} | {rho} | {a80} |')
    L += ['', 'Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC']
    for t in tags + [f'ridge(Stage A emb + {t} CST)' for t in hyb]:
        up_a = t.startswith('ridge(')
        for b in [x for x in order if x != t and (x == 'ridge(Stage A emb)' or not x.startswith('ridge(')) and (not up_a or x == 'ridge(Stage A emb)' or x == t.split('+ ')[1].split(' CST')[0] or x == 'odf_ebr')]:
            ga, gb = G[t], G[b]; up_b = b.startswith('ridge(')
            f = lambda x: mets(ga.iloc[x.index], False) - mets(gb.iloc[x.index], up_b)
            dd = boot(ga.assign(pat=ga.pat), lambda x: mets(ga.loc[x.index], up_a) - mets(gb.loc[x.index], up_b)); md = mets(ga, up_a) - mets(gb, up_b)
            L.append(f'- {t} vs {b}: r {md[0]:+.3f} [{np.percentile(dd[:, 0], 2.5):+.3f}, {np.percentile(dd[:, 0], 97.5):+.3f}] | MAE {md[1]:+.1f} [{np.percentile(dd[:, 1], 2.5):+.1f}, {np.percentile(dd[:, 1], 97.5):+.1f}] | AUROC {md[2]:+.3f} [{np.percentile(dd[:, 2], 2.5):+.3f}, {np.percentile(dd[:, 2], 97.5):+.3f}]')
    L += ['', '## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)', '', '| Model | ' + ' | '.join(BM_NAMES[i][:14] for i in res[tags[0] + '__d']['bm_use']) + ' | mean (B-scan) | mean (volume) |', '|' + '---|' * (len(res[tags[0] + '__d']['bm_use']) + 3)]
    for t in tags:
        d = res[t + '__d']; bu = d['bm_use']; P, Y, PV, YV = [], [], [], []
        for k in range(5):
            ix = [R2I[r] for r in d['test']['rid'][k]]; b = T['bm'][ix][:, :, bu]; lab = (b >= 0).all((1, 2)) | (b >= 0).any((1, 2))
            P.append(d['test']['bp'][k][lab].reshape(-1, len(bu))); Y.append(b[lab].reshape(-1, len(bu)))
            PV.append(d['test']['bp'][k][lab].astype(np.float32).max(1)); YV.append(b[lab].max(1))
        P, Y, PV, YV = map(np.concatenate, (P, Y, PV, YV)); a_b, a_v = [], []
        for j in range(len(bu)):
            ok = Y[:, j] >= 0; a_b.append(roc_auc_score(Y[ok, j], P[ok, j]) if 0 < Y[ok, j].mean() < 1 else np.nan)
            ok = YV[:, j] >= 0; a_v.append(roc_auc_score(YV[ok, j], PV[ok, j]) if 0 < YV[ok, j].mean() < 1 else np.nan)
        L.append(f'| {t} | ' + ' | '.join(f'{x:.2f}' for x in a_b) + f' | {np.nanmean(a_b):.3f} | {np.nanmean(a_v):.3f} |')
    txt = '\n'.join(L) + '\n'; open(os.path.join(V7, 'stage_a', 'results', 'ODF_SUMMARY.md'), 'w').write(txt); print(txt)


if __name__ == '__main__':
    main()
