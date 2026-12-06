"""P1-E1 step 3: score the existing rule-based ILM/BM extractor (v7 oct_thickness.boundaries, unchanged) on Duke DME (Chiu 2015)
against both expert graders. Boundary rows: 0 = ILM, 7 = BM. Only columns annotated by the grader(s) are scored. MAE in px and um
(3.87 um/px axial, Spectralis); inter-grader MAE as the ceiling. Bootstrap CI over subjects (10)."""
import glob, sys, json, numpy as np, scipy.io as sio
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code')
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns); boundaries, clean = ns['boundaries'], ns['clean']
UM = 3.87; rows = []
for f in sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat')):
    m = sio.loadmat(f); im, L1, L2 = m['images'], m['manualLayers1'].astype(float), m['manualLayers2'].astype(float)
    for z in range(im.shape[2]):
        g1, g2 = L1[:, :, z], L2[:, :, z]
        if not (np.isfinite(g1[0]).any() and np.nansum(g1[0]) > 0): continue
        b_ = im[:, :, z].astype(np.uint8).copy(); b_[b_ == 255] = 0; ilm, bm = boundaries(b_)   # Duke export pads with 255: set to background; ilm, bm = clean(ilm)[0], clean(bm)[0]
        for b, pred in ((0, ilm), (7, bm)):
            for gi, g in ((1, g1[b]), (2, g2[b])):
                v = np.isfinite(g) & (g > 0) & np.isfinite(pred)
                if v.sum(): rows.append((f[-6:-4], z, b, gi, float(np.abs(pred[v] - (g[v] - 1)).mean()), int(v.sum())))
            v = np.isfinite(g1[b]) & np.isfinite(g2[b]) & (g1[b] > 0) & (g2[b] > 0)
            if v.sum(): rows.append((f[-6:-4], z, b, 0, float(np.abs(g1[b][v] - g2[b][v]).mean()), int(v.sum())))
R = np.array([(int(s), z, b, g, e, n) for s, z, b, g, e, n in rows]); out = {}; rng = np.random.default_rng(0); subs = np.unique(R[:, 0])
for b, nm in ((0, 'ILM'), (7, 'BM')):
    for g, gn in ((1, 'rule vs grader1'), (2, 'rule vs grader2'), (0, 'grader1 vs grader2')):
        S = R[(R[:, 2] == b) & (R[:, 3] == g)]; per = np.array([S[S[:, 0] == s, 4].mean() for s in subs])
        bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        out[f'{nm} {gn}'] = dict(mae_px=float(per.mean()), mae_um=float(per.mean() * UM), ci_um=[float(lo * UM), float(hi * UM)], n_bscans=int(len(S)))
        print(f'{nm:3s} {gn:20s} MAE {per.mean():5.2f} px = {per.mean()*UM:5.1f} um [{lo*UM:.1f}, {hi*UM:.1f}]  ({len(S)} B-scans)')
json.dump(out, open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/P1-E1_rule_on_duke.json', 'w'), indent=1)
