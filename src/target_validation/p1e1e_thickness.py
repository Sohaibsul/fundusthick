"""P1-E1e (protocol_log 2026-11-26): diagnostic + thickness-aware LOSO selection of the Duke graph-search boundaries (no training)."""
import glob, json, numpy as np, scipy.io as sio
from multiprocessing import Pool
import p1e1c_loso as L
UM = L.UM; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/P1-E1e_thickness.json'


def subj(f):
    S = L.subject(f); m = sio.loadmat(f); fl = []
    for z in range(61):
        if np.nansum(m['manualLayers1'][:, :, z][0]) <= 0: continue
        fl.append((np.nan_to_num(m['manualFluid1'][:, :, z]) > 0).any(0))
    assert len(fl) == len(S); return [(P, g1, g2, fc) for (P, g1, g2), fc in zip(S, fl)]


if __name__ == '__main__':
    fs = sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))
    with Pool(6) as p: S = p.map(subj, fs)
    nS = len(S); nC = len(L.CFG)
    def cols(s, gi):   # per subject: arrays over valid columns of g ILM/BM, predicted ILM/BM per config, fluid flag
        G, PI, PB, FL = [], [], [], []
        for P, g1, g2, fc in S[s]:
            g = (g1, g2)[gi]; v = (g[0] > 0) & (g[7] > 0) & np.isfinite(P[:, 0]).all(0) & np.isfinite(P[:, 1]).all(0)
            G.append(np.stack([g[0][v] - 1, g[7][v] - 1])); PI.append(P[:, 0][:, v]); PB.append(P[:, 1][:, v]); FL.append(fc[v])
        return np.concatenate(G, 1), np.concatenate(PI, 1), np.concatenate(PB, 1), np.concatenate(FL)
    C = {(s, gi): cols(s, gi) for s in range(nS) for gi in (0, 1)}
    # P1-E1c selection reproduced (separate ILM / BM, criterion boundary MAE vs grader 1)
    def sel_sep(t):
        tr = [s for s in range(nS) if s != t]; out = []
        for k in (0, 1):
            best = None
            for ci in range(nC):
                E = [C[(s, 0)][1 + k][ci] - C[(s, 0)][0][k] for s in tr]; off = np.median(np.concatenate(E)); sc = np.mean([np.mean(np.abs(e - off)) for e in E])
                if best is None or sc < best[0]: best = (sc, ci, off)
            out.append(best[1:])
        return out
    def sel_thk(t):
        tr = [s for s in range(nS) if s != t]; best = None
        for ci in range(nC):
            for cb in range(nC):
                R = [(C[(s, 0)][2][cb] - C[(s, 0)][1][ci]) - (C[(s, 0)][0][1] - C[(s, 0)][0][0]) for s in tr]; off = np.median(np.concatenate(R))
                sc = np.mean([np.mean(np.abs(r - off)) for r in R])
                if best is None or sc < best[0]: best = (sc, ci, cb, off)
        return best[1:]
    res = {}
    for name, fn in (('P1-E1c separate', 'sep'), ('thickness-aware', 'thk')):
        for gi, gn in ((0, 'g1'), (1, 'g2')):
            T, Ts, Ef, En, Ei, Eb = [], [], [], [], [], []
            for t in range(nS):
                G, PI, PB, FL = C[(t, gi)]
                if fn == 'sep': (ci, oi), (cb, ob) = sel_sep(t); il = PI[ci] - oi; bm = PB[cb] - ob
                else:
                    ci, cb, off = sel_thk(t); (_, oi), _ = sel_sep(t); il = PI[ci] - oi; bm = PB[cb] - (off + oi)   # thickness offset carried by BM
                th = (bm - il) - (G[1] - G[0]); T.append(np.mean(np.abs(th))); Ts.append(np.mean(th)); Ef.append(np.abs(th[FL]).mean() if FL.any() else np.nan); En.append(np.abs(th[~FL]).mean())
                Ei.append(np.mean(np.abs(il - G[0]))); Eb.append(np.mean(np.abs(bm - G[1])))
            r = dict(thick_mae_um=np.mean(T) * UM, thick_bias_um=np.mean(Ts) * UM, thick_mae_fluid_um=np.nanmean(Ef) * UM, thick_mae_nofluid_um=np.mean(En) * UM, ilm_mae_um=np.mean(Ei) * UM, bm_mae_um=np.mean(Eb) * UM)
            res[f'{name}|{gn}'] = r; print(f"{name:16s} vs {gn}: thickness MAE {r['thick_mae_um']:.2f} um (bias {r['thick_bias_um']:+.2f}; fluid cols {r['thick_mae_fluid_um']:.2f}, no-fluid {r['thick_mae_nofluid_um']:.2f}) | ILM {r['ilm_mae_um']:.2f} BM {r['bm_mae_um']:.2f}", flush=True)
    json.dump(res, open(OUT, 'w'), indent=1, default=float); print('P1E1E_DONE')
