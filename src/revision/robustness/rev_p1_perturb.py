"""REV P1-18 (amendment 2026-12-24 15:10): IR-image perturbations on the token-free FundusThick members odf_ebr s0-2 (each on its own
test folds), same CST read-out (centre rule, as chosen on validation)  and the per-fold validation calibration of the clean predictions."""
import os, sys, io, math, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
src = open(f'{V7}/stage_a/code/train_odf_rev.py').read(); g = {'__name__': 'tor'}; exec(src[:src.index('def main(')], g)
dev = torch.device('cuda'); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1); G = g['G']; BOX = ((G // 2 - 18, G // 2 + 18), (G // 2 - 18, G // 2 + 18)); TAGS = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2']
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
def jpeg(a, q=30):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'JPEG', quality=q); return np.array(Image.open(b).convert('RGB'))
def perturb(x, kind):                                   # x (B,3,224,224) float 0..1 on GPU
    if kind == 'clean': return x
    if kind.startswith('shift'):
        s = 10 if kind == 'shift+10' else -10; return F.pad(x, (10, 10, 10, 10), mode='replicate')[:, :, 10 - s:10 - s + 224, 10 - s:10 - s + 224]
    if kind.startswith('rot'):
        a = (10 if kind == 'rot+10' else -10) * math.pi / 180; th = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], device=x.device, dtype=x.dtype)[None].repeat(len(x), 1, 1)
        return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='border', align_corners=False)
    if kind.startswith('blur'):
        sg = float(kind[-1]); r = int(3 * sg); k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sg * sg)); k = k / k.sum()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    raise ValueError(kind)
KINDS = ['clean', 'shift+10', 'shift-10', 'rot+10', 'rot-10', 'blur1', 'blur2', 'jpeg30']
fold = T['fold']; rids = T['rid']; res = {kd: {} for kd in KINDS}   # res[kind][tag] = dict rid -> calibrated CST
for tag in TAGS:
    d = E.load(tag); ab = {}
    for k in range(5):                                  # calibration a, b from the stored clean validation predictions (as cst_oof, fovea rule)
        vr, vc = d['val']['rid'][k], E.cst_centre(d['val']['mu'][k]);   # centre read-out, the rule chosen on validation for odf_ebr (cst_rule)
        yv = T['cst_label'][[R2I[r] for r in vr]]; ok = np.isfinite(yv) & np.isfinite(vc); ab[k] = np.polyfit(vc[ok], yv[ok], 1)
    for k in range(5):
        m = g['EbrahimiUNet'](len(g['BM_USE'])); m.load_state_dict(torch.load(f'{V7}/stage_a/checkpoints/odf/{tag}_fold{k}.pt', map_location='cpu', weights_only=False)['model']); m.to(dev).eval()
        te = [r for r in d['test']['rid'][k] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200]
        ir = np.stack([np.load(f'{V6}/cache/olives_u8_v2/{r}.npz')['ir'] for r in te])
        for kd in KINDS:
            src_ir = np.stack([jpeg(a) for a in ir]) if kd == 'jpeg30' else ir; MU = []
            for s in range(0, len(te), 16):
                x = torch.from_numpy(src_ir[s:s + 16]).to(dev).permute(0, 3, 1, 2).float() / 255; x = perturb(x, 'clean' if kd == 'jpeg30' else kd); x = (x - MEAN) / STD   # ImageNet normalisation after the perturbation, as train_odf batch()
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): mu, _, _ = m(None, x)
                MU.append((mu.float() * g['TS'] + g['TM']).cpu().numpy())
            c = E.cst_centre(np.concatenate(MU)); a, b = ab[k]; res[kd].setdefault(tag, {}).update(dict(zip(te, a * c + b)))
        del m; torch.cuda.empty_cache(); print(tag, k, flush=True)
rid = sorted(set.intersection(*[set(res[kd][t]) for kd in KINDS for t in TAGS])); y = np.array([lab[r] for r in rid]); yb = y >= 300
pat = np.array([T['patient'][R2I[r]] for r in rid]); S = {kd: np.mean([[res[kd][t][r] for r in rid] for t in TAGS], 0) for kd in KINDS}
stored = np.mean([E.cst_oof(E.load(t)).set_index('rid').loc[rid, 'cal'].values for t in TAGS], 0)
dfc = np.abs(S['clean'] - stored); np.savez(f'{OUT}/perturb_S.npz', rid=np.array(rid), stored=stored, **S)
up = np.unique(pat); pid = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([pid[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
L = ['# REV P1-18 perturbation test (token-free FundusThick members odf_ebr s0-2, 3-seed average)', '', f'{len(rid)} labelled visits, {yb.sum()} ci-DME;'
     f' check recomputed vs stored clean CST: median |diff| {np.median(dfc):.2f}, 95th pct {np.percentile(dfc, 95):.2f}, max {dfc.max():.1f} um; r {np.corrcoef(S["clean"], stored)[0, 1]:.4f}; stored AUROC {roc_auc_score(yb, stored):.3f}, r {pearsonr(y, stored)[0]:.3f}, MAE {np.abs(y - stored).mean():.1f}', '',
     '| Input | AUROC | r | MAE (um) | AUROC change vs clean [95% CI] |', '|---|---|---|---|---|']
for kd in KINDS:
    s = S[kd]; a = roc_auc_score(yb, s)
    if kd == 'clean': L.append(f'| clean | {a:.3f} | {pearsonr(y, s)[0]:.3f} | {np.abs(y - s).mean():.1f} | – |'); continue
    dd = np.array([roc_auc_score(yb[b], s[b]) - roc_auc_score(yb[b], S['clean'][b]) for b in B if 0 < yb[b].mean() < 1])
    L.append(f'| {kd} | {a:.3f} | {pearsonr(y, s)[0]:.3f} | {np.abs(y - s).mean():.1f} | {a - roc_auc_score(yb, S["clean"]):+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}] |')
open(f'{OUT}/REV_P1_PERTURB.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
