"""Stage A Amendment 11 (2026-10-27): token probe. Does each OCTCube-IR patch token predict the OCT-derived thickness under its own
16x16-pixel patch? Ridge (closed form, alpha on the validation fold) token -> local thickness, 5 patient folds, out-of-fold.
Rows: aligned f (blocks 24/18/12), zero-shot zs (24/18/12), shuffled (aligned tokens of another visit), position-only.
Writes results/TOKEN_PROBE.md and results/token_probe_oof.npz."""
import os
import numpy as np
V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; TD = os.path.join(V7, 'cache', 'ir_tokens'); OUT = os.path.join(V7, 'stage_a', 'results')
ALPHAS = [1.0, 10.0, 1e2, 1e3, 1e4]; NTR = 60000; LORA = bool(os.environ.get('PROBE_LORA'))   # Amendment 12 rows

T = np.load(os.path.join(V7, 'cache', 'odf_targets.npz'), allow_pickle=True)
th = T['thick_fixed'].astype(np.float32); N = len(th)
blk = th.reshape(N, 14, 4, 14, 4).transpose(0, 1, 3, 2, 4).reshape(N, 196, 16)
ok = np.isfinite(blk).sum(-1) >= 12; y_all = np.where(ok, np.nanmean(np.where(np.isfinite(blk), blk, np.nan), -1), np.nan)
fold, pat = T['fold'], T['patient']
trids = np.load(os.path.join(TD, 'rids.npy')); pos_in_tok = {r: i for i, r in enumerate(trids)}; tix = np.array([pos_in_tok[r] for r in T['rid']])
rng = np.random.default_rng(0); SHUF = {}


def patches(vis):
    v, p = np.nonzero(ok[vis]); return vis[v], p


def ridge_fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; ym = y.mean(); G = Z.T @ Z; b = Z.T @ (y - ym); ev, U = np.linalg.eigh(G); Ub = U.T @ b
    return mu, sd, ym, {a: U @ (Ub / (ev + a)) for a in ALPHAS}


def run(tok_file_of_fold):
    """tok_file_of_fold(k) -> token file used for every visit when fold k is the test fold."""
    pred = np.full((N, 196), np.nan, np.float32); chosen = []
    for k in range(5):
        vf = (k + 1) % 5; tok = np.load(tok_file_of_fold(k), mmap_mode='r')
        tr_v, tr_p = patches(np.nonzero((fold != k) & (fold != vf))[0]); s = rng.choice(len(tr_v), min(NTR, len(tr_v)), replace=False); tr_v, tr_p = tr_v[s], tr_p[s]
        get = lambda v, p: np.asarray(tok[tix[v], p], np.float32) if not SHUF else np.asarray(tok[tix[SHUF['map'][v]], p], np.float32)
        Xtr = get(tr_v, tr_p); mu, sd, ym, W = ridge_fit(Xtr, y_all[tr_v, tr_p]); del Xtr
        va_v, va_p = patches(np.nonzero(fold == vf)[0]); Xva = (get(va_v, va_p) - mu) / sd
        err = {a: np.mean(np.abs(Xva @ w + ym - y_all[va_v, va_p])) for a, w in W.items()}; a = min(err, key=err.get); chosen.append(a); del Xva
        te_v, te_p = patches(np.nonzero(fold == k)[0])
        for i in range(0, len(te_v), 50000):
            vv, pp = te_v[i:i + 50000], te_p[i:i + 50000]; pred[vv, pp] = (get(vv, pp) - mu) / sd @ W[a] + ym
        del tok
    return pred, chosen


def posmean():
    pred = np.full((N, 196), np.nan, np.float32); pm_all = np.full((N, 196), np.nan, np.float32)
    for k in range(5):
        vf = (k + 1) % 5; tr = (fold != k) & (fold != vf); pm = np.nanmean(np.where(ok[tr], y_all[tr], np.nan), 0)
        te = fold == k; pred[te] = pm[None]; pm_all[te] = pm[None]
    return pred, pm_all


def mets(pred, pm, sel=None):
    m = ok & np.isfinite(pred) if sel is None else sel; y, p, q = y_all[m], pred[m], pm[m]
    return np.array([np.corrcoef(p, y)[0, 1], np.mean(np.abs(p - y)), np.corrcoef(p - q, y - q)[0, 1]])


def main():
    P, PM = {}, None; P['position-only'], PM = posmean(); notes = {}
    f = lambda L: (lambda k: os.path.join(TD, f'f{k}' + ('' if L == 24 else f'_b{L}') + '.npy'))
    z = lambda L: (lambda k: os.path.join(TD, 'zs' + ('' if L == 24 else f'_b{L}') + '.npy'))
    ROWS = (('aligned (block 24)', f(24)), ('zero-shot (block 24)', z(24)), ('aligned (block 18)', f(18)), ('zero-shot (block 18)', z(18)),
            ('aligned (block 12)', f(12)), ('zero-shot (block 12)', z(12)))
    if LORA: ROWS = (('aligned (block 24)', f(24)), ('zero-shot (block 24)', z(24)), ('thickness-trained LoRA (block 24)', lambda k: os.path.join(TD, f'odf_ebrlora{k}.npy')))
    for name, fn in ROWS:
        P[name], notes[name] = run(fn); print(name, 'alpha', notes[name], mets(P[name], PM), flush=True)
    perm = np.arange(N)
    for k in range(5):                       # shuffled: tokens of a random other visit of the same fold (same patch position)
        ix = np.nonzero(fold == k)[0]
        for i in ix: perm[i] = rng.choice(ix[pat[ix] != pat[i]])   # a visit of a different patient
    SHUF['map'] = perm; P['shuffled (aligned, other visit)'], notes['shuffled'] = run(f(24)); SHUF.clear()
    common = ok.copy()
    for p in P.values(): common &= np.isfinite(p)
    L = ['# Stage A token probe (Amendment 11): token -> OCT thickness under the same patch', '',
         f'{int(common.sum())} test patches ({int(common.any(1).sum())} visits, 87 patients), pooled out-of-fold over 5 patient folds. '
         'Target = mean OCT-derived thickness (um) under the 16x16-pixel patch. "Beyond position" = r after removing the mean thickness of '
         'each patch position (training folds), i.e. what the token adds to "where on the retina it is".', '',
         '| Tokens | r | MAE (um) | beyond-position r | alpha per fold |', '|---|---|---|---|---|']
    for n, p in P.items():
        v = mets(p, PM, common); L.append(f'| {n} | {v[0]:.3f} | {v[1]:.1f} | {v[2]:.3f} | {notes.get(n, notes.get("shuffled") if "shuffled" in n else "-")} |')
    vis_pat = pat; pats = np.unique(pat); by = {q: np.nonzero(vis_pat == q)[0] for q in pats}; brng = np.random.default_rng(1)
    L += ['', 'Paired differences (patient-cluster bootstrap 1000): r | MAE | beyond-position r']
    PAIRS = (('aligned (block 24)', 'zero-shot (block 24)'), ('aligned (block 24)', 'shuffled (aligned, other visit)'), ('aligned (block 24)', 'position-only'),
             ('aligned (block 18)', 'zero-shot (block 18)'), ('aligned (block 12)', 'zero-shot (block 12)'))
    if LORA: PAIRS = (('thickness-trained LoRA (block 24)', 'aligned (block 24)'), ('thickness-trained LoRA (block 24)', 'zero-shot (block 24)'), ('aligned (block 24)', 'zero-shot (block 24)'))
    for a, b in PAIRS:
        d0 = mets(P[a], PM, common) - mets(P[b], PM, common); D = []
        for _ in range(1000):
            vis = np.concatenate([by[q] for q in brng.choice(pats, len(pats))]); sel = np.zeros_like(common); sel_idx = vis
            Pa, Pb, Pm, Y, C = P[a][sel_idx], P[b][sel_idx], PM[sel_idx], y_all[sel_idx], common[sel_idx]
            ya, pa, pb, q = Y[C], Pa[C], Pb[C], Pm[C]
            ma = np.array([np.corrcoef(pa, ya)[0, 1], np.mean(np.abs(pa - ya)), np.corrcoef(pa - q, ya - q)[0, 1]])
            mb = np.array([np.corrcoef(pb, ya)[0, 1], np.mean(np.abs(pb - ya)), np.corrcoef(pb - q, ya - q)[0, 1]]) if b != 'position-only' else np.array([np.corrcoef(pb, ya)[0, 1], np.mean(np.abs(pb - ya)), 0.0])
            D.append(ma - mb)
        lo, hi = np.nanpercentile(np.array(D), [2.5, 97.5], 0)
        L.append(f'- {a} vs {b}: r {d0[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | MAE {d0[1]:+.1f} [{lo[1]:+.1f}, {hi[1]:+.1f}] | beyond-position r {d0[2]:+.3f} [{lo[2]:+.3f}, {hi[2]:+.3f}]')
    open(os.path.join(OUT, 'TOKEN_PROBE_LORA.md' if LORA else 'TOKEN_PROBE.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    np.savez_compressed(os.path.join(OUT, 'token_probe_lora_oof.npz' if LORA else 'token_probe_oof.npz'), **{n.replace(' ', '_'): p for n, p in P.items()}, posmean=PM, target=y_all, rid=T['rid'])


if __name__ == '__main__':
    main()
