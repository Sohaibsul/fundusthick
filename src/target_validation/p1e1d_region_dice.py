"""P1-E1d (2026-11-25): the P1-E1c LOSO boundaries scored as a SEGMENTATION of the retina (region ILM..BM) on Duke DME, no training,
no new selection. Same 10 subjects, same B-scans, same leave-one-subject-out config + offset choice (against grader 1) as P1-E1c.
Per A-scan column the retina is the interval [ILM, BM); overlap is computed with sub-pixel boundaries. Columns: those where both
graders drew ILM and BM and the extractor gave both boundaries. Dice / IoU pooled per subject, then averaged over subjects (as P1-E1c),
95% CI by subject bootstrap. Reported: extractor vs grader 1, vs grader 2, and grader 1 vs grader 2 (inter-grader reference)."""
import glob, json, numpy as np
from multiprocessing import Pool
import p1e1c_loso as L

OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/P1-E1d_region_dice.json'


def dice_iou(a_il, a_bm, b_il, b_bm):
    la, lb = np.clip(a_bm - a_il, 0, None), np.clip(b_bm - b_il, 0, None)
    ov = np.clip(np.minimum(a_bm, b_bm) - np.maximum(a_il, b_il), 0, None)
    return ov.sum(), la.sum(), lb.sum()


if __name__ == '__main__':
    fs = sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))
    with Pool(6) as p: S = p.map(L.subject, fs)
    nS = len(S); CFG = L.CFG
    def signed(s, k, ci):
        r = []
        for P, g1, g2 in S[s]:
            g = g1[(0, 7)[k]]; v = np.isfinite(g) & (g > 0) & np.isfinite(P[ci, k]); r.append(P[ci, k][v] - (g[v] - 1))
        return np.concatenate(r)
    E = {(s, k, ci): signed(s, k, ci) for s in range(nS) for k in (0, 1) for ci in range(len(CFG))}
    PRED = {}
    for t in range(nS):                                   # identical LOSO selection to P1-E1c
        tr = [s for s in range(nS) if s != t]
        for k in (0, 1):
            best = None
            for ci in range(len(CFG)):
                off = np.median(np.concatenate([E[(s, k, ci)] for s in tr])); sc = np.mean([np.mean(np.abs(E[(s, k, ci)] - off)) for s in tr])
                if best is None or sc < best[0]: best = (sc, ci, off)
            PRED[(t, k)] = (best[1], best[2])
    R = {'ext_vs_g1': [], 'ext_vs_g2': [], 'g1_vs_g2': []}; ncol = 0; nb = 0
    for t in range(nS):
        acc = {k: np.zeros(3) for k in R}
        for P, g1, g2 in S[t]:
            il = P[PRED[(t, 0)][0], 0] - PRED[(t, 0)][1]; bm = P[PRED[(t, 1)][0], 1] - PRED[(t, 1)][1]
            v = (g1[0] > 0) & (g1[7] > 0) & (g2[0] > 0) & (g2[7] > 0) & np.isfinite(g1[0]) & np.isfinite(g1[7]) & np.isfinite(g2[0]) & np.isfinite(g2[7]) & np.isfinite(il) & np.isfinite(bm)
            a1, b1, a2, b2 = g1[0][v] - 1, g1[7][v] - 1, g2[0][v] - 1, g2[7][v] - 1
            acc['ext_vs_g1'] += dice_iou(il[v], bm[v], a1, b1); acc['ext_vs_g2'] += dice_iou(il[v], bm[v], a2, b2); acc['g1_vs_g2'] += dice_iou(a1, b1, a2, b2)
            ncol += int(v.sum()); nb += 1
        for k in R:
            ov, la, lb = acc[k]; R[k].append((2 * ov / (la + lb), ov / (la + lb - ov)))
    rng = np.random.default_rng(0); res = {'n_subjects': nS, 'n_bscans': nb, 'n_columns': ncol}
    for k, v in R.items():
        v = np.array(v); bs = v[rng.integers(0, nS, (10000, nS))].mean(1)
        res[k] = {'dice': float(v[:, 0].mean()), 'dice_ci': [float(x) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
                  'iou': float(v[:, 1].mean()), 'iou_ci': [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])], 'per_subject_dice': [float(x) for x in v[:, 0]]}
        print(f"{k}: Dice {res[k]['dice']:.4f} [{res[k]['dice_ci'][0]:.4f}, {res[k]['dice_ci'][1]:.4f}] | IoU {res[k]['iou']:.4f} [{res[k]['iou_ci'][0]:.4f}, {res[k]['iou_ci'][1]:.4f}]", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1); print('P1E1D_DONE', nb, 'B-scans', ncol, 'columns')
