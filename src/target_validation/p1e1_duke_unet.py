"""P1-E1: OCT B-scan segmentation network on Duke DME (Chiu 2015). Plain 2D U-Net (base 32), 9 region classes
(0 vitreous, 1..7 layers between the 8 manual boundaries, 8 below BM) + 1 fluid channel. Labels: grader 1, loss only on annotated
columns (region) / annotated B-scans (fluid). 5-fold by subject (2 subjects per fold), seed s. Inputs: Duke 255-padding -> 0,
/255, crop columns to the annotated span of the grader. Outputs per test B-scan saved for scoring against both graders.
Adoption rule (protocol): use network boundaries for OLIVES targets only if ILM and BM MAE < rule-based (8.9/9.8 um vs grader 1)."""
import argparse, glob, json, os, numpy as np, scipy.io as sio, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--out', required=True); a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'
fs = sorted(glob.glob('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data/duke_dme/raw/2015_BOE_Chiu/*.mat')); data = []
for si, f in enumerate(fs):
    m = sio.loadmat(f); im = m['images']
    for z in range(61):
        L1 = m['manualLayers1'][:, :, z].astype(float)
        if np.nansum(L1[0]) <= 0: continue
        x = im[:, :, z].astype(np.float32); x[x == 255] = 0; H, W = x.shape; ok = np.all(np.isfinite(L1) & (L1 > 0), 0)
        reg = np.full((H, W), -1, np.int64); yy = np.arange(H)[:, None]
        cls = (yy >= (L1 - 1)[:, None, :].transpose(1, 0, 2).reshape(8, 1, W)).sum(0) if False else (yy[None] >= (L1 - 1)[:, None, :]).sum(0)
        reg[:, ok] = cls[:, ok]; fl = np.nan_to_num(m['manualFluid1'][:, :, z]) > 0
        data.append(dict(s=si, z=z, x=x / 255., reg=reg, fl=fl.astype(np.float32), L1=L1, L2=m['manualLayers2'][:, :, z].astype(float),
                         F2=(np.nan_to_num(m['manualFluid2'][:, :, z]) > 0), ok=ok))
def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s, c=32, k=10):
        super().__init__(); ch = [c, 2*c, 4*c, 8*c, 16*c]; s.d = nn.ModuleList([blk(1 if i == 0 else ch[i-1], ch[i]) for i in range(5)])
        s.u = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i-1], 2, 2) for i in range(4, 0, -1)]); s.b = nn.ModuleList([blk(2*ch[i-1], ch[i-1]) for i in range(4, 0, -1)]); s.h = nn.Conv2d(c, k, 1)
    def forward(s, x):
        f = []
        for i, d in enumerate(s.d): x = d(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
        for u, b, sk in zip(s.u, s.b, f[-2::-1]): x = b(torch.cat([u(x), sk], 1))
        return s.h(x)
def bounds(p):  # region argmax (H,W) -> ILM, BM rows (first row with class>=1, first row with class 8)
    H = p.shape[0]; ilm = np.argmax(p >= 1, 0).astype(float); bm = np.where((p >= 8).any(0), np.argmax(p >= 8, 0), np.nan).astype(float); return ilm, bm
res = []; subs = np.arange(10); folds = np.array_split(np.random.default_rng(0).permutation(10), 5); os.makedirs(a.out, exist_ok=True)
for k, te in enumerate(folds):
    tr = [d for d in data if d['s'] not in te]; ts = [d for d in data if d['s'] in te]
    net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        net.train(); rng = np.random.default_rng(a.seed * 1000 + ep)
        for i in rng.permutation(len(tr)).reshape(-1, 1)[:]:
            d = tr[i[0]]; c0 = rng.integers(0, 768 - 512); x = d['x'][:, c0:c0+512]; r = d['reg'][:, c0:c0+512]; fl = d['fl'][:, c0:c0+512]
            if rng.random() < 0.5: x, r, fl = x[:, ::-1], r[:, ::-1], fl[:, ::-1]
            g = rng.uniform(0.8, 1.2); x = np.clip(x * g, 0, 1)
            X = torch.tensor(x.copy())[None, None].float().to(dev); out = net(X)
            R = torch.tensor(r.copy())[None].to(dev); Fm = torch.tensor(fl.copy())[None, None].to(dev)
            lr_ = F.cross_entropy(out[:, :9], R, ignore_index=-1); pf = torch.sigmoid(out[:, 9:]); lf = F.binary_cross_entropy_with_logits(out[:, 9:], Fm) + 1 - (2 * (pf * Fm).sum() + 1) / (pf.sum() + Fm.sum() + 1)
            opt.zero_grad(); (lr_ + lf).backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        for d in ts:
            out = net(torch.tensor(d['x'])[None, None].float().to(dev)); p = out[0, :9].argmax(0).cpu().numpy(); fp = torch.sigmoid(out[0, 9]).cpu().numpy()
            ilm, bm = bounds(p); e = {}
            for gn, L, FG in (('g1', d['L1'], d['fl'] > 0), ('g2', d['L2'], d['F2'])):
                for b, pr in ((0, ilm), (7, bm)):
                    v = np.isfinite(L[b]) & (L[b] > 0) & np.isfinite(pr); e[f'{b}_{gn}'] = float(np.abs(pr[v] - (L[b][v] - 1)).mean()) if v.any() else np.nan
                pf = fp > 0.5; e[f'fl_{gn}'] = [int((pf & FG).sum()), int(pf.sum()), int(FG.sum())]
            e['fl_gg'] = [int(((d['fl'] > 0) & d['F2']).sum()), int((d['fl'] > 0).sum()), int(d['F2'].sum())]; res.append(dict(s=int(d['s']), z=d['z'], fold=k, **e))
            np.savez_compressed(f"{a.out}/pred_s{d['s']}_z{d['z']}.npz", reg=p.astype(np.uint8), fluid=(fp * 255).astype(np.uint8))
    print(f'fold {k} done', flush=True)
json.dump(res, open(f'{a.out}/per_bscan.json', 'w')); UM = 3.87
for key, nm in (('0', 'ILM'), ('7', 'BM')):
    for g in ('g1', 'g2'): print(f'{nm} vs {g}: MAE {np.nanmean([r[f"{key}_{g}"] for r in res]) * UM:.1f} um')
for g in ('g1', 'g2', 'gg'):
    t = np.array([r[f'fl_{g}'] for r in res]).sum(0); print(f'fluid Dice vs {g} (pooled): {2*t[0]/max(t[1]+t[2],1):.3f}')
print('DUKEDONE')
