"""REV P1-14 (protocol_log 2026-12-23): same classifier trained with OCT-derived ci-DME labels on all visits; validation still on clinical labels.
Baseline (Amendment 14): Varadarajan et al. 2020, Nat. Commun. 11, 130 -- an Inception-v3 classifier (Gulshan et al. recipe) that
predicts OCT-derived ci-DME from the fundus photograph, multi-task with intraretinal fluid (IRF) and subretinal fluid (SRF) presence.
Re-implemented on OLIVES IR fundus, same 5 patient folds as ODF+: ImageNet Inception-v3 (timm inception_v3.tv_in1k), input 299 x 299,
three sigmoid heads with masked BCE (ci-DME = clinical CST >= 300 um on labelled visits; IRF / SRF = grader-marked on any B-scan of the
visit, labelled volumes only), the same augmentation as our ODF models, Adam lr 1e-4, up to 30 epochs, patience 8, batch 16, epoch chosen
on the validation-fold ci-DME AUROC. Writes results/odf/varadarajan_oof.csv (out-of-fold ci-DME probability for every test visit).
usage: train_dme_cls.py --test_fold k"""
import argparse, math, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--test_fold', type=int, required=True); ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--batch', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-4); a = ap.parse_args()
    import timm
    torch.manual_seed(0); np.random.seed(0); dev = torch.device('cuda'); k = a.test_fold; vf = (k + 1) % 5
    T = np.load(os.path.join('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/stage_a_v3', 'cache', 'odf_targets.npz'), allow_pickle=True); fold = T['fold']; N = len(fold); BN = list(T['bm_names'])
    c = T['cst_label'].astype(np.float32); okc = np.isfinite(c) & (c >= 100) & (c <= 1200)
    bm = T['bm']; labb = (bm >= 0).any((1, 2))
    Y = np.full((N, 3), np.nan, np.float32)
    co = T['cst_oct'].astype(np.float32); oko = np.isfinite(co); Y[oko, 0] = (co[oko] >= 300)   # REV P1-14: OCT-derived ci-DME label for every visit with a target
    for j, nm in ((1, 'Fluid (IRF)'), (2, 'Fluid (SRF)')): Y[labb, j] = (bm[labb, :, BN.index(nm)] == 1).any(1)
    ir = np.stack([np.load(os.path.join(V6, 'cache', 'olives_u8_v2', f'{r}.npz'))['ir'] for r in T['rid']])
    has = np.isfinite(Y).any(1)
    tr = np.nonzero((fold != k) & (fold != vf) & has)[0]; va = np.nonzero((fold == vf) & okc)[0]; te = np.nonzero(fold == k)[0]
    model = timm.create_model('inception_v3.tv_in1k', pretrained=True, num_classes=3, aux_logits=False).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    pos = np.nansum(Y[tr], 0); neg = np.sum(np.isfinite(Y[tr]), 0) - pos; pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 20), device=dev, dtype=torch.float32)

    def batch(ix, train):
        im = torch.from_numpy(ir[ix]).to(dev).permute(0, 3, 1, 2).float() / 255
        if train:                                          # same augmentation as the ODF models: rotation +-20, h-flip, zoom 0.8-1.2, brightness 0.5-1.7
            n = len(ix); ang = torch.empty(n, device=dev).uniform_(-20, 20) * math.pi / 180; zm = torch.empty(n, device=dev).uniform_(0.8, 1.2); fl = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
            th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = torch.cos(ang) / zm * fl; th[:, 0, 1] = -torch.sin(ang) / zm; th[:, 1, 0] = torch.sin(ang) / zm * fl; th[:, 1, 1] = torch.cos(ang) / zm
            im = F.grid_sample(im, F.affine_grid(th, im.shape, align_corners=False), align_corners=False); im = (im * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.5, 1.7)).clamp(0, 1)
        im = F.interpolate(im, size=(299, 299), mode='bilinear', align_corners=False); return (im - MEAN) / STD

    @torch.no_grad()
    def predict(ix):
        model.eval(); out = []
        for s in range(0, len(ix), 64):
            with torch.autocast('cuda', dtype=torch.bfloat16): out.append(torch.sigmoid(model(batch(ix[s:s + 64], False)).float()).cpu().numpy())
        return np.concatenate(out)

    best, bad, ck = -1, 0, os.path.join(V7, 'stage_a', 'checkpoints', 'odf', f'varadarajan_v3octlab_fold{k}.pt')
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(tr); tl = 0; nb = 0
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            ix = perm[s:s + a.batch]; y = torch.from_numpy(Y[ix]).to(dev); m = torch.isfinite(y)
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = model(batch(ix, True)).float()
            l = (F.binary_cross_entropy_with_logits(lg, torch.nan_to_num(y), pos_weight=pw, reduction='none') * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); tl += l.item(); nb += 1
        pv = predict(va)[:, 0]; auc = roc_auc_score(Y[va, 0], pv); print(f'ep {ep + 1} loss {tl / max(nb, 1):.4f} | val ci-DME AUROC {auc:.4f}', flush=True)
        if auc > best: best, bad = auc, 0; torch.save(model.state_dict(), ck)
        else:
            bad += 1
            if bad >= a.patience: break
    model.load_state_dict(torch.load(ck, map_location=dev)); P = predict(te)
    f = os.path.join(V7, 'stage_a', 'results', 'odf', 'varadarajan_v3octlab_oof.csv'); old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    new = pd.DataFrame(dict(rid=T['rid'][te], fold=k, p_cidme=P[:, 0], p_irf=P[:, 1], p_srf=P[:, 2]))
    pd.concat([old[old.fold != k] if len(old) else old, new]).to_csv(f, index=False); print(f'VARADONE fold {k} best val AUROC {best:.4f}', flush=True)


if __name__ == '__main__':
    main()
