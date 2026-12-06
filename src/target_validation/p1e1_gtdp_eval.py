import glob, sys, numpy as np, scipy.io as sio
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code'); from gtdp_boundaries import refine
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/code/oct_thickness.py').read()
ns = {}; exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def boundaries'):src.index('def volume')], ns)
UM = 3.87; band = int(sys.argv[1]) if len(sys.argv) > 1 else 10; E = {0: {}, 7: {}}; T = []; SG = {0: [], 7: []}
for si, f in enumerate(sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat'))):
    m = sio.loadmat(f); E[0][si] = []; E[7][si] = []
    for z in range(61):
        g = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(g[0]) <= 0: continue
        b = m['images'][:, :, z].astype(np.uint8).copy(); b[b == 255] = 0; ilm0, bm0 = ns['boundaries'](b); ilm0, bm0 = ns['clean'](ilm0)[0], ns['clean'](bm0)[0]
        ilm, bm = refine(b, ilm0, bm0, band=band)
        for k, p in ((0, ilm), (7, bm)):
            v = np.isfinite(g[k]) & (g[k] > 0) & np.isfinite(p); d = p[v] - (g[k][v] - 1); E[k][si] += list(np.abs(d)); SG[k] += list(d)
        v = (g[0] > 0) & (g[7] > 0) & np.isfinite(ilm) & np.isfinite(bm); T += list(np.abs((bm - ilm)[v] - (g[7] - g[0])[v]))
print(f'band {band}: ILM {np.mean([np.mean(E[0][s]) for s in E[0]])*UM:.1f} um (bias {np.mean(SG[0]):+.2f} px) | BM {np.mean([np.mean(E[7][s]) for s in E[7]])*UM:.1f} um (bias {np.mean(SG[7]):+.2f} px) | thickness {np.mean(T)*UM:.1f} um')
