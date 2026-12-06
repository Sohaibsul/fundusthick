import numpy as np, json
from scipy.stats import norm
from sklearn.metrics import average_precision_score
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; T = np.load(f'{V7}/cache/odf_targets.npz', allow_pickle=True)
rid2i = {int(r): i for i, r in enumerate(T['rid'])}; P, M, Y, V = [], [], [], []
for k in range(5):
    z = np.load(f'{V7}/stage_a/results/odf/odf_ebrx_fold{k}.npz')
    for j, r in enumerate(z['test_rid']):
        i = rid2i[int(r)]; t = T['thick_fixed'][i].astype(np.float32); ok = np.isfinite(t)
        if ok.sum() < 50: continue
        mu, sd = z['test_mu'][j].astype(np.float32), np.maximum(z['test_sd'][j].astype(np.float32), 1.0)
        P.append((1 - norm.cdf((300 - mu) / sd))[ok]); M.append(mu[ok]); Y.append(t[ok] > 300); V.append(T['patient'][i])
pats = np.array(V); up = np.unique(pats); print('visits', len(P), 'patients', len(up))
def stats(idx):
    p = np.concatenate([P[i] for i in idx]); m = np.concatenate([M[i] for i in idx]); y = np.concatenate([Y[i] for i in idx])
    dice = lambda pr: 2 * (pr & y).sum() / max(pr.sum() + y.sum(), 1)
    return average_precision_score(y, p), dice(p >= 0.5), dice(m > 300), y.mean()
base = stats(range(len(P))); rng = np.random.default_rng(0); bs = []
byp = {u: np.where(pats == u)[0] for u in up}
for _ in range(500):
    idx = np.concatenate([byp[u] for u in rng.choice(up, len(up))]); bs.append(stats(idx)[:3])
lo, hi = np.percentile(bs, [2.5, 97.5], 0)
pv = [2 * ((P[i] >= .5) & Y[i]).sum() / max((P[i] >= .5).sum() + Y[i].sum(), 1) for i in range(len(P)) if Y[i].any()]
out = dict(aupr=base[0], aupr_ci=[lo[0], hi[0]], dice=base[1], dice_ci=[lo[1], hi[1]], dice_mu_only=base[2], dice_mu_ci=[lo[2], hi[2]], prevalence=base[3], per_visit_dice_mean=float(np.mean(pv)), n_visits_with_thickening=len(pv))
print(json.dumps(out, indent=1)); json.dump(out, open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/P1-E2a_thickened_region.json', 'w'), indent=1)
