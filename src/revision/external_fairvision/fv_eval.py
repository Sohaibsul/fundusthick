"""REV P1-EXT (pre-registered 2026-12-24 17:28): score the FairVision DR TEST split ONCE.
Usage: fv_eval.py <v1|v3>   (preprocessing variant fixed by choice.json)
Primary: Pearson r, FundusThick predicted central thickness (uncalibrated disc r=3 read-out) vs OCT-derived central thickness (px),
bootstrap 95% CI (2000, seed 0; one image per patient). Rule: CI lower bound > 0.3 = thickness information transfers.
Secondary: Spearman rho; map-level r (37x37 box cells, per image, averaged); AUROC OCT-thick (> Validation 90th percentile);
AUROC vision-threatening DR (label 'dr' of data_summary_dr.csv); paired bootstrap of every method against FundusThick.
Exclusions as pre-registered: SLO mean < 10; OCT map invalid > 15%; non-finite reference."""
import sys, json, csv, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/results/fairvision'
SET = sys.argv[1]; VAR = json.load(open(f'{R}/choice.json'))['chosen']; THR = json.load(open(f'{R}/choice.json'))['oct_thick_threshold_px']
P = f'{R}/pred/{SET}_Test_{VAR}'
E = ['f', 'zs', 'rfg', 'dinol']
PLAIN = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2']
TOK = [{'f': 'odf_ebrtok'}.get(e, f'odf_ebrtok_{e}') + ('' if s == 0 else f'_s{s}') for e in E for s in range(3)]
LF = [f'rev_tok_{e}_nobm_s{s}' for e in E for s in range(3)]
METHODS = {'DeepRT': ['odf_deeprt'], 'Ebrahimi, single': ['odf_ebr'], 'Ebrahimi, seed average': ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)],
           'FundusThick, single network': ['odf_ebrtok_multi'], 'FundusThick, token networks only': TOK,
           'FundusThick': PLAIN + TOK, 'FundusThick, without biomarker labels': PLAIN + LF}
if SET == 'v3':  # v3 tags as written by fv_infer.py: odf_ebrtok -> v3_ebrtok_f, odf_* -> v3_*, rev_tok_{e}_nobm_s{s} -> v3_lf_{e}_s{s}
    import os, re; have = {f[:-4] for f in os.listdir(P)}
    def v3tag(t):
        m = re.match(r'rev_tok_(\w+?)_nobm_s(\d)', t)
        if m: return f'v3_lf_{m.group(1)}_s{m.group(2)}'
        if t.startswith('odf_ebrtok') and not re.match(r'odf_ebrtok_(zs|rfg|dinol|multi)', t): t = t.replace('odf_ebrtok', 'odf_ebrtok_f', 1)
        return 'v3_' + t[4:].replace('ebrtok_multi', 'multi')
    METHODS = {k: [v3tag(t) for t in v] for k, v in METHODS.items()}
    miss = {k: [t for t in v if t not in have] for k, v in METHODS.items()}; assert not any(miss.values()), miss
ids = np.load(f'{P}/ids.npy')
yy, xx = np.mgrid[0:56, 0:56]; disc = np.hypot(yy - 28, xx - 28) <= 3; B = slice(10, 47)  # box G//2 +- 18 = 37 cells
z = [np.load(f'{R}/ref/Test/{i}.npz') for i in ids]
c = np.array([float(a['c_thick']) for a in z]); inv = np.array([float(a['invalid']) for a in z]); sm = np.array([float(a['slo_mean']) for a in z])
M37 = np.stack([a['map37'] for a in z]).astype(np.float32)
lab = {r['filename'][5:10]: r for r in csv.DictReader(open(f'{N}/data/fairvision_dr/data_summary_dr.csv'))}
vt = np.array([lab[i]['dr'] == 'vision threatening dr' for i in ids]); assert all(lab[i]['use'] == 'test' for i in ids)
ex = dict(n_all=len(ids), slo_dark=int((sm < 10).sum()), oct_invalid=int(((sm >= 10) & (inv > 0.15)).sum()), ref_nonfinite=int(((sm >= 10) & (inv <= 0.15) & ~np.isfinite(c)).sum()))
keep = np.isfinite(c) & (inv <= 0.15) & (sm >= 10); ex['n_kept'] = int(keep.sum())
c = c[keep]; M37 = M37[keep]; vt = vt[keep]; thick = c > THR; ex['oct_thick'] = int(thick.sum()); ex['vt'] = int(vt.sum())

def rank(a): return np.argsort(np.argsort(a)).astype(float)
def pear(a, b): return float(np.corrcoef(a, b)[0, 1])
def auc(s, y):
    r = rank(s) + 1; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def mapr(pm):
    out = []
    for p, m in zip(pm, M37):
        ok = np.isfinite(m)
        if ok.sum() > 10 and np.std(p[ok]) > 0 and np.std(m[ok]) > 0: out.append(np.corrcoef(p[ok], m[ok])[0, 1])
        else: out.append(np.nan)
    return np.array(out)

PC, MR = {}, {}
for k, tags in METHODS.items():
    mu = np.mean([np.load(f'{P}/{t}.npy').astype(np.float32) for t in tags], 0)[keep]
    PC[k] = mu[:, disc].mean(1); MR[k] = mapr(mu[:, B, B])
def stats(k, ix):
    p, cc = PC[k][ix], c[ix]
    return dict(r=pear(p, cc), rho=pear(rank(p), rank(cc)), map_r=float(np.nanmean(MR[k][ix])), auc_thick=auc(p, thick[ix]), auc_vt=auc(p, vt[ix]))
rng = np.random.default_rng(0); n = len(c); boots = [rng.integers(0, n, n) for _ in range(2000)]
REF = 'FundusThick'; res = {}
for k in METHODS:
    pt = stats(k, np.arange(n)); bs = [stats(k, ix) for ix in boots]; br = [stats(REF, ix) for ix in boots] if k != REF else bs
    res[k] = {m: dict(est=pt[m], ci=[float(np.percentile([b[m] for b in bs], 2.5)), float(np.percentile([b[m] for b in bs], 97.5))]) for m in pt}
    if k != REF:
        for m in pt:
            d = [b[m] - q[m] for b, q in zip(bs, br)]
            res[k][m]['diff_vs_ft15'] = dict(est=pt[m] - stats(REF, np.arange(n))[m], ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
lo = res[REF]['r']['ci'][0]
out = dict(set=SET, variant=VAR, exclusions=ex, oct_thick_threshold_px=THR, primary=dict(r=res[REF]['r'], rule='CI lower bound > 0.3', transfers=bool(lo > 0.3)), methods=res)
json.dump(out, open(f'{R}/test_eval_{SET}.json', 'w'), indent=1)
L = [f'# REV P1-EXT FairVision Test ({SET} set, preprocessing {VAR})', '', f'Exclusions: {ex}', '',
     f'PRIMARY FundusThick r = {res[REF]["r"]["est"]:.3f} [{res[REF]["r"]["ci"][0]:.3f}, {res[REF]["r"]["ci"][1]:.3f}] -> transfers (lower bound > 0.3): {lo > 0.3}', '',
     '| Method | r | Spearman | map r | AUROC OCT-thick | AUROC VT-DR | r diff vs FT15 |', '|---|---|---|---|---|---|---|']
for k, v in res.items():
    f = lambda m: f"{v[m]['est']:.3f} [{v[m]['ci'][0]:.3f}, {v[m]['ci'][1]:.3f}]"
    d = v['r'].get('diff_vs_ft15'); ds = f"{d['est']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d else '--'
    L.append(f"| {k} | {f('r')} | {f('rho')} | {f('map_r')} | {f('auc_thick')} | {f('auc_vt')} | {ds} |")
open(f'{N}/code/review/REV_P1_EXT_{SET}.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
