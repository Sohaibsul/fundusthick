"""Stage A v8 novelty (2026-10-22): OCT-Distilled Fundus (ODF) head - dense OCT knowledge on the IR fundus, fundus-only at test time.

Idea. Stage A aligned the IR-fundus encoder with the OCT volume (contrastive, global). ODF turns that alignment into DENSE, clinically
readable outputs: from the IR fundus alone it predicts (1) a retinal-thickness map of the macula, (2) a per-pixel uncertainty of that
thickness (heteroscedastic Gaussian likelihood) and (3) maps of OCT biomarkers (fluid, DRT/ME, hyper-reflective foci, ...).
Supervision comes only from the OCT of the same visit, transported onto the fundus grid (build_targets.py):
  * thickness: OCT-derived thickness map (oct_thickness.py) inside the cube box, every visit (3038)
  * biomarkers: OLIVES B-scan-level labels are 1-D (one label per B-scan LINE); the predicted 2-D map is pooled along the line of
    that B-scan on the fundus (log-sum-exp = soft "anywhere on this line") and trained with BCE -> 2-D maps from line labels.
No clinical label (CST, DME) is used for training; clinical CST is the evaluation target.

Architectures (--arch):
  tokens  : frozen OCTCube-IR patch tokens (cache_ir_tokens.py; --enc f = our Stage A model of the test fold, zs = published zero-shot)
            + IR image stem, light decoder to a 56 x 56 grid (proposed when --enc f)
  unet    : ResNet34 U-Net trained end-to-end on the IR image (ImageNet init) = Ebrahimi et al. 2026 style baseline (NIR -> thickness)
Options: --loss nll (proposed) / l1, --bm_w biomarker weight (0 = off), --box fixed / vam (registration ablation).
Protocol: 5 patient folds; test fold k, validation fold k+1 (early stopping on validation thickness MAE), train = other 3.
Writes stage_a/results/odf/<tag>_fold<k>.npz (test-fold predictions) and checkpoints/odf/<tag>_fold<k>.pt."""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; V3 = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/stage_a_v3'
G = 56; TM, TS = 280.0, 60.0
BM_USE = [1, 3, 4, 5, 6, 7, 8, 10, 11]   # biomarkers with B-scan prevalence >= 3 %: EZ disruption, IR hemorrhages, IR HRF, PAVF, FAVF, preretinal, vitreous debris, DRT/ME, IRF


def cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Heads(nn.Module):
    def __init__(self, c, k):
        super().__init__(); self.mu = nn.Conv2d(c, 1, 1); self.lv = nn.Conv2d(c, 1, 1); self.bm = nn.Conv2d(c, k, 1)
        nn.init.zeros_(self.lv.weight); nn.init.zeros_(self.lv.bias); nn.init.constant_(self.bm.bias, -2.0)

    def forward(self, f): return self.mu(f)[:, 0], self.lv(f)[:, 0].clamp(-6, 6), self.bm(f)


class TokenODF(nn.Module):
    def __init__(self, k):
        super().__init__(); self.ln = nn.LayerNorm(1024); self.proj = nn.Linear(1024, 256)
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True), cbr(32, 64), nn.MaxPool2d(2))   # 224 -> 56
        self.d1 = cbr(256, 128); self.d2 = cbr(128 + 64, 96); self.d3 = cbr(96, 96); self.drop = nn.Dropout2d(0.1); self.h = Heads(96, k)

    def forward(self, tok, img):
        B = tok.shape[0]; t = self.proj(self.ln(tok.float())).transpose(1, 2).reshape(B, 256, 14, 14)
        x = F.interpolate(self.d1(t), size=(G, G), mode='bilinear', align_corners=False)
        return self.h(self.d3(self.drop(self.d2(torch.cat([x, self.stem(img)], 1)))))


class UNetODF(nn.Module):
    def __init__(self, k):
        super().__init__(); import timm
        self.enc = timm.create_model('resnet34', pretrained=True, features_only=True, out_indices=(1, 2, 3, 4))   # strides 4..32
        self.l4 = cbr(512, 256); self.l3 = cbr(256 + 256, 192); self.l2 = cbr(192 + 128, 128); self.l1 = cbr(128 + 64, 96); self.d3 = cbr(96, 96)
        self.drop = nn.Dropout2d(0.1); self.h = Heads(96, k)

    def forward(self, tok, img):
        f1, f2, f3, f4 = self.enc(img); up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        x = self.l4(f4); x = self.l3(torch.cat([up(x, f3), f3], 1)); x = self.l2(torch.cat([up(x, f2), f2], 1)); x = self.l1(torch.cat([up(x, f1), f1], 1))
        return self.h(self.d3(self.drop(x)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al. 2018): channel attention then spatial attention."""
    def __init__(self, c, r=8):
        super().__init__(); self.mlp = nn.Sequential(nn.Conv2d(c, max(c // r, 4), 1), nn.ReLU(True), nn.Conv2d(max(c // r, 4), c, 1)); self.sp = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class EbrahimiUNet(nn.Module):
    """Faithful re-implementation of Ebrahimi et al. 2026 (J Pers Med): U-Net with an ImageNet EfficientNet-B0 encoder and CBAM on the skip
    connections, thickness map only; trained with lambda * MSE + (1 - lambda) * (1 - SSIM), lambda 0.4 (--loss mse_ssim)."""
    def __init__(self, k):
        super().__init__(); import timm
        self.enc = timm.create_model('efficientnet_b0', pretrained=True, features_only=True, out_indices=(1, 2, 3, 4)); ch = self.enc.feature_info.channels()   # 24, 40, 112, 320
        self.att = nn.ModuleList([CBAM(c) for c in ch[:3]])
        self.l4 = cbr(ch[3], 192); self.l3 = cbr(192 + ch[2], 128); self.l2 = cbr(128 + ch[1], 96); self.l1 = cbr(96 + ch[0], 96); self.d3 = cbr(96, 96); self.h = Heads(96, k)

    def forward(self, tok, img):
        f1, f2, f3, f4 = self.enc(img); up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        f1, f2, f3 = self.att[0](f1), self.att[1](f2), self.att[2](f3)
        x = self.l4(f4); x = self.l3(torch.cat([up(x, f3), f3], 1)); x = self.l2(torch.cat([up(x, f2), f2], 1)); x = self.l1(torch.cat([up(x, f1), f1], 1))
        x = self.d3(x)
        if x.shape[-1] != 56: x = F.adaptive_avg_pool2d(x, 56)   # REV P1-10: higher input resolution, output pooled to the 56 x 56 target grid
        return self.h(x)


class EbrTokODF(EbrahimiUNet):
    """CUA-Net ODF+ (2026-10-23): the Ebrahimi EfficientNet-B0/CBAM U-Net plus (i) the OCTCube-IR fine-tuned tokens (14x14, Stage A
    encoder) concatenated at the stride-16 decoder level, (ii) heteroscedastic NLL + SSIM, (iii) line-pooled B-scan biomarker heads."""
    def __init__(self, k, din=1024):
        super().__init__(k); ch = self.enc.feature_info.channels(); self.ln = nn.LayerNorm(din); self.proj = nn.Linear(din, 128)
        self.l3 = cbr(192 + ch[2] + 128, 128)

    def forward(self, tok, img):
        f1, f2, f3, f4 = self.enc(img); up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        f1, f2, f3 = self.att[0](f1), self.att[1](f2), self.att[2](f3)
        t = self.proj(self.ln(tok.float().permute(0, 2, 3, 1))).permute(0, 3, 1, 2)                       # (B, 128, 14, 14)
        x = self.l4(f4); x = self.l3(torch.cat([up(x, f3), f3, up(t, f3)], 1)); x = self.l2(torch.cat([up(x, f2), f2], 1)); x = self.l1(torch.cat([up(x, f1), f1], 1))
        return self.h(self.d3(x))


class LoRALinear(nn.Module):
    """Amendment 12: frozen Linear + low-rank update (B zero-initialised, so training starts from the frozen layer)."""
    def __init__(self, base, r=8, alpha=16):
        super().__init__(); self.base = base; self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01); self.B = nn.Parameter(torch.zeros(base.out_features, r)); self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.s


class EbrLoraODF(EbrTokODF):
    """CUA-Net ODF+ with the OCTCube-IR fundus tower inside (Amendment 12): tokens are computed on the fly from the augmented image;
    the tower is frozen except LoRA (rank 8) on Wqkv / out_proj / fc1 / fc2 of its last n_lora blocks, trained with the ODF+ thickness
    and biomarker losses, so the tokens learn local OCT thickness. Blocks before them run without gradients."""
    def __init__(self, k, tower, n_lora=8):
        super().__init__(k); self.tower = tower; tr = self.trunk = getattr(tower, 'trunk', tower); self.n0 = len(tr.blocks) - n_lora
        tower.to(torch.bfloat16)                                         # frozen weights in bf16 (fits next to other GPU jobs)
        for p_ in tower.parameters(): p_.requires_grad = False
        for blk in tr.blocks[self.n0:]:
            for parent, name in ((blk.mixer, 'Wqkv'), (blk.mixer, 'out_proj'), (blk.mlp, 'fc1'), (blk.mlp, 'fc2')):
                setattr(parent, name, LoRALinear(getattr(parent, name)))

    def train(self, mode=True):
        super().train(mode); self.tower.eval(); return self          # no dropout / drop-path inside the tower

    def tokens(self, img):
        tr = self.trunk; x = img.to(torch.bfloat16)                     # ImageNet-normalised image, exactly as CachedOLIVES fed the tower when the tokens were cached
        with torch.no_grad():
            x = tr.patch_embed(x)
            if tr.cls_embed: x = torch.cat((tr.cls_token.expand(x.shape[0], -1, -1), x), 1)
            x = tr.pos_drop(x + tr.pos_embed); res = None
            for blk in tr.blocks[:self.n0]: x, res = blk(x, res) if tr.use_flash_attn else (blk(x), None)
        for blk in tr.blocks[self.n0:]: x, res = blk(x, res) if tr.use_flash_attn else (blk(x), None)
        return x[:, -196:].transpose(1, 2).reshape(x.shape[0], 1024, 14, 14)   # last-block output, as cache_ir_tokens.py

    def forward(self, tok, img):
        return super().forward(self.tokens(img), img)

    def trainable_state(self):
        return {k_: v for k_, v in self.state_dict().items() if not k_.startswith('tower.') or '.A' in k_[-2:] or '.B' in k_[-2:]}


class _RL(nn.Module):
    """Keras resnet_layer of DeepRT: (BN-ReLU-)conv in pre-activation order (conv_first=False), or conv(-BN-ReLU) when conv_first."""
    def __init__(self, i, o, k=3, s=1, act=True, bn=True, conv_first=False):
        super().__init__(); self.cf = conv_first; self.conv = nn.Conv2d(i, o, k, s, k // 2); self.bn = nn.BatchNorm2d(o if conv_first else i) if bn else None; self.act = act
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x):
        if self.cf:
            x = self.conv(x); x = self.bn(x) if self.bn is not None else x; return F.relu(x) if self.act else x
        x = self.bn(x) if self.bn is not None else x; x = F.relu(x) if self.act else x; return self.conv(x)


class _Bottleneck(nn.Module):
    def __init__(self, i, o, s, first_of_net):
        super().__init__(); self.a = _RL(i, i, 1, s, act=not first_of_net, bn=not first_of_net); self.b = _RL(i, i, 3); self.c = _RL(i, o, 1)
        self.sc = _RL(i, o, 1, s, act=False, bn=False, conv_first=True) if (i != o or s != 1) else None

    def forward(self, x):
        y = self.c(self.b(self.a(x))); return (self.sc(x) if self.sc is not None else x) + y


def _cblock(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, k, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DeepRT(nn.Module):
    """Baseline (Amendment 14): Holmberg et al. 2020, Nat. Mach. Intell., IR fundus -> OCT retinal thickness, re-implemented in PyTorch from
    the public code (github.com/theislab/DeepRT, thickness_prediction/model.py + params.json): ResNet-v2 bottleneck encoder (enc_filters 8,
    6 stages, 2 blocks each, from scratch), U-Net decoder with transposed convolutions (dec_filters 32), dropout 0.1, input 256 x 256,
    linear 1-channel output, MAE loss, SGD lr 1e-3 momentum 0.9, batch 10. The full-resolution output is area-averaged to our 56 x 56 grid
    (the last layer is a 1 x 1 linear conv, so pooling features first is the same map)."""
    def __init__(self, k, enc=8, dec=32, drop=0.1):
        super().__init__(); self.stem = _RL(3, enc, 3, conv_first=True); st, c = [], enc
        for si, s in enumerate((1, 2, 2, 2, 2, 2)):
            o = c * 4 if si == 0 else c
            st.append(nn.Sequential(_Bottleneck(c, o, s, si == 0), _Bottleneck(o, o, 1, False))); c = o
        self.stages = nn.ModuleList(st); self.bn = nn.BatchNorm2d(c); self.drop = nn.Dropout(drop)
        chs = [dec * 32, dec * 16, dec * 8, dec * 4, dec * 2]; self.ups, self.blocks = nn.ModuleList(), nn.ModuleList(); prev = c
        for ch in chs:
            self.ups.append(nn.ConvTranspose2d(prev, ch, 3, 2, 1, output_padding=1)); self.blocks.append(_cblock(ch + c, ch)); prev = ch
        self.h = Heads(prev, k)

    def forward(self, tok, img):
        x = self.stem(F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)); skips = []
        for st in self.stages: x = st(x); skips.append(x)
        x = F.relu(self.bn(x))
        for i, (u, b) in enumerate(zip(self.ups, self.blocks)): x = b(self.drop(torch.cat([u(x), skips[-2 - i]], 1)))
        return self.h(F.adaptive_avg_pool2d(x, (G, G)))


def ssim_loss(mu, y, m, L=4.0):
    """1 - SSIM on the OCT box (target NaN outside / at failed columns filled with the prediction, so they add no error)."""
    yf = torch.where(m, y, mu.detach()); C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2; k = 7; pool = lambda t: F.avg_pool2d(t[:, None], k, 1, k // 2)[:, 0]
    mx, my = pool(mu), pool(yf); sx, sy, sxy = pool(mu * mu) - mx ** 2, pool(yf * yf) - my ** 2, pool(mu * yf) - mx * my
    ss = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sx + sy + C2)); mm = m.float()
    return 1 - (ss * mm).sum() / mm.sum().clamp_min(1)


def line_pool(bm_logits, rows, cols, tau=4.0):
    """bm_logits (B, K, G, G); rows (B, 49) grid row per B-scan; cols (B, 2) -> (B, 49, K) soft-max over the B-scan line."""
    B, K = bm_logits.shape[:2]; ar = torch.arange(G, device=bm_logits.device)
    line = bm_logits[torch.arange(B, device=rows.device)[:, None], :, rows.long(), :]                     # (B, 49, K, G)
    m = ((ar[None] >= cols[:, :1]) & (ar[None] <= cols[:, 1:])).float()[:, None, None, :]               # (B, 1, 1, G)
    z = line * tau + torch.log(m + 1e-9); return (torch.logsumexp(z, -1) - torch.log(m.sum(-1) + 1e-9)) / tau


def cst_from_mu(mu, box):
    """mu (N, G, G) um; fovea = thinnest point of the smoothed central third of the box; CST = mean in a 1 mm disc (box side = 6 mm)."""
    out = np.full(len(mu), np.nan, np.float32); (y0, y1), (x0, x1) = box; S = (x1 - x0 + 1); r = S / 12.0
    yy, xx = np.mgrid[0:G, 0:G]
    from scipy import ndimage
    for i, m in enumerate(mu):
        sm = ndimage.gaussian_filter(m.astype(np.float32), 1.0); a, b = y0 + S // 3, x0 + S // 3; sub = sm[a:a + S // 3, b:b + S // 3]
        cy, cx = np.unravel_index(sub.argmin(), sub.shape); cy += a; cx += b; d = np.hypot(yy - cy, xx - cx) <= r; out[i] = m[d].mean()
    return out


def ir_tower(k):
    """Amendment 12: the fold-k Thesis-1 OCTCube-IR encoder (never saw fold k); needs the OCTCube environment (v4/venv_octcube)."""
    import sys; sys.path.insert(0, os.path.join(V6, 'stage_a', 'code')); import octcube_common as oc
    C2 = os.path.join(V6, 'stage_a', 'checkpoints_v2'); ck = os.path.join(C2, 'a1_v2_siglip_b64_hn' if k == 0 else f'a2_fold{k}', 'best.pt')
    m, _ = oc.build_model(ck, device='cpu'); return m.text


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arch', choices=['tokens', 'unet', 'ebrahimi', 'ebrtok', 'ebrlora', 'deeprt'], default='tokens'); ap.add_argument('--enc', choices=['multi', 'f', 'zs', 'rfg', 'dinol'], default='f')
    ap.add_argument('--loss', choices=['nll', 'l1', 'mse_ssim', 'nll_ssim', 'bnll_ssim'], default='nll'); ap.add_argument('--centre_w', type=float, default=1.0, help='Amendment 26: loss weight of the central 1 mm (inner ring gets the mean of this and 1)'); ap.add_argument('--bm_w', type=float, default=0.5); ap.add_argument('--box', choices=['fixed', 'vam'], default='fixed')
    ap.add_argument('--test_fold', type=int, required=True); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--batch', type=int, default=32); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tag', required=True); ap.add_argument('--res', type=int, default=224); ap.add_argument('--train_frac', type=float, default=1.0)
    ap.add_argument('--load_tag', default=None, help='Amendment 11 shuffle test: no training, load <load_tag>_fold<k>.pt and only predict')
    ap.add_argument('--tok_shuffle', action='store_true', help='Amendment 11: every visit gets the tokens of a random visit of ANOTHER patient in the same fold')
    ap.add_argument('--opt', choices=['adamw', 'sgd'], default='adamw', help='sgd = SGD momentum 0.9, weight decay 1e-4 (DeepRT baseline)')
    ap.add_argument('--init_tag', default=None, help='Amendment 12: initialise the ODF+ part from <init_tag>_fold<k>.pt')
    ap.add_argument('--tok_layers', default='24', help='ViT blocks whose tokens are concatenated (24 = last; Amendment 9: 12,18,24)')
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device('cuda'); k = a.test_fold; vf = (k + 1) % 5
    T = np.load(os.path.join(V3, 'cache', 'odf_targets.npz'), allow_pickle=True); fold = T['fold']; N = len(fold)   # REV v3: refined (LOSO graph-search) targets
    thick = T[f'thick_{a.box}'].astype(np.float32); rows = T[f'rows_{a.box}']; cols = T[f'cols_{a.box}']; bm = T['bm'][:, :, BM_USE].astype(np.float32)
    wv = np.ones(N, np.float32)
    if a.box == 'vam': c = T['conf']; wv = np.clip((c - np.percentile(c, 10)) / (np.percentile(c, 90) - np.percentile(c, 10)), 0.1, 1.0).astype(np.float32)   # registration confidence
    ir = np.stack([np.load(os.path.join(V6, 'cache', 'olives_u8_v2', f'{r}.npz'))['ir'] for r in T['rid']])
    if a.res != 224: ir = np.stack([np.load(os.path.join(V7, 'cache', f'olives_ir{a.res}', f'{r}.npy')) for r in T['rid']])   # REV P1-10          # (N, 224, 224, 3) uint8
    tok = np.load(os.path.join(V7, 'cache', 'ir_tokens', f'{a.enc}{k}.npy' if a.enc == 'f' else f'{a.enc}.npy'), mmap_mode='r') if a.arch in ('tokens', 'ebrtok') and a.enc != 'multi' else None
    if a.arch == 'ebrtok' and a.enc == 'multi':   # Amendment 26: OCT-aligned + RETFound-Green + DINOv2-L tokens concatenated in one model
        tok = np.concatenate([np.load(os.path.join(V7, 'cache', 'ir_tokens', n), mmap_mode='r') for n in (f'f{k}.npy', 'rfg.npy', 'dinol.npy')], 2)   # Amendment 15: rfg / dinol = other frozen foundation models
    LYR = [int(x) for x in a.tok_layers.split(',')]
    if tok is not None and LYR != [24]:   # Amendment 9: intermediate blocks concatenated on the channel axis
        tok = np.concatenate([np.load(os.path.join(V7, 'cache', 'ir_tokens', (f'{a.enc}{k}' if a.enc == 'f' else 'zs') + ('' if L == 24 else f'_b{L}') + '.npy'), mmap_mode='r') for L in LYR], 2)
    if tok is not None: tok = np.ascontiguousarray(tok)
    if a.tok_shuffle:
        rs = np.random.default_rng(0); pm = np.arange(len(fold)); pt = T['patient']
        for f_ in range(5):
            ix_ = np.nonzero(fold == f_)[0]
            for i in ix_: pm[i] = rs.choice(ix_[pt[ix_] != pt[i]])
        tok = tok[pm]
    tr, va, te = np.nonzero((fold != k) & (fold != vf))[0], np.nonzero(fold == vf)[0], np.nonzero(fold == k)[0]
    if a.train_frac < 1:   # REV P1-10 learning curve: a random share of the training PATIENTS (numpy default_rng(0)); validation and test unchanged
        pt = T['patient']; up_ = np.unique(pt[tr]); keep = np.random.default_rng(0).choice(up_, int(round(a.train_frac * len(up_))), replace=False); tr = tr[np.isin(pt[tr], keep)]
    K = len(BM_USE); pos = (bm[tr] == 1).sum((0, 1)); neg = (bm[tr] == 0).sum((0, 1)); pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 20), device=dev, dtype=torch.float32)
    model = {'tokens': TokenODF, 'unet': UNetODF, 'ebrahimi': EbrahimiUNet, 'ebrtok': EbrTokODF, 'ebrlora': EbrLoraODF, 'deeprt': DeepRT}[a.arch](*((K, tok.shape[-1]) if a.arch == 'ebrtok' else (K, ir_tower(k)) if a.arch == 'ebrlora' else (K,))).to(dev)
    lr = a.lr or 3e-4
    if a.init_tag: print('init', a.init_tag, model.load_state_dict(torch.load(os.path.join(V7, 'stage_a', 'checkpoints', 'odf', f'{a.init_tag}_fold{k}.pt'), map_location=dev)['model'], strict=False).unexpected_keys, flush=True)
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr, weight_decay=1e-2) if a.opt == 'adamw' else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4); steps = max(1, a.epochs * math.ceil(len(tr) / a.batch))   # >= 1 so --epochs 0 (shuffle test) works
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def batch(ix, train):
        im = torch.from_numpy(ir[ix]).to(dev).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(thick[ix]).to(dev)
        if train:
            g = torch.empty(len(ix), 1, 1, 1, device=dev); im = ((im - 0.5) * g.uniform_(0.8, 1.2) + 0.5 + torch.empty_like(g).uniform_(-0.08, 0.08)).clamp(0, 1)
            if a.arch in ('ebrahimi', 'ebrtok', 'ebrlora', 'deeprt'):        # Ebrahimi 2026 augmentation: rotation +-20 deg, horizontal flip, brightness 0.5-1.7, zoom 0.8-1.2 (image and target together)
                n = len(ix); ang = torch.empty(n, device=dev).uniform_(-20, 20) * math.pi / 180; zm = torch.empty(n, device=dev).uniform_(0.8, 1.2); fl = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
                th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = torch.cos(ang) / zm * fl; th[:, 0, 1] = -torch.sin(ang) / zm; th[:, 1, 0] = torch.sin(ang) / zm * fl; th[:, 1, 1] = torch.cos(ang) / zm
                im = F.grid_sample(im, F.affine_grid(th, im.shape, align_corners=False), align_corners=False)
                mk = torch.isfinite(y).float()[:, None]; yy = torch.nan_to_num(y)[:, None]; gr = F.affine_grid(th, yy.shape, align_corners=False)
                ms = F.grid_sample(mk, gr, align_corners=False); ys = F.grid_sample(yy * mk, gr, align_corners=False); y = torch.where(ms[:, 0] > 0.9, ys[:, 0] / ms[:, 0].clamp_min(1e-6), torch.full_like(ys[:, 0], float('nan')))
                im = (im * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.5, 1.7)).clamp(0, 1)
        t = torch.from_numpy(tok[ix]).to(dev) if tok is not None else None
        if t is not None and a.arch == 'ebrtok':
            t = t.float().transpose(1, 2).reshape(len(ix), t.shape[-1], 14, 14)                                     # token grid, warped with the image
            if train: t = F.grid_sample(t, F.affine_grid(th, t.shape, align_corners=False), align_corners=False)
        im = (im - MEAN) / STD
        return t, im, y, torch.from_numpy(rows[ix]).to(dev), torch.from_numpy(cols[ix]).to(dev), torch.from_numpy(bm[ix]).to(dev), torch.from_numpy(wv[ix]).to(dev)

    gy, gx = np.mgrid[0:56, 0:56]; rr = np.hypot(gy - 28, gx - 28)   # Amendment 26: centre-weighted loss (1 mm disc = radius 3 cells, inner ring = radius 9)
    CW = torch.tensor(np.where(rr <= 3, a.centre_w, np.where(rr <= 9, (a.centre_w + 1) / 2, 1.0)), dtype=torch.float32, device=dev)

    def losses(out, y, r, c, b, w):
        mu, lv, bl = out; m = torch.isfinite(y); yn = (torch.nan_to_num(y) - TM) / TS
        if a.loss == 'nll': e = 0.5 * (torch.exp(-lv) * (mu - yn) ** 2 + lv)
        elif a.loss == 'mse_ssim': e = 0.4 * (mu - yn) ** 2
        elif a.loss == 'nll_ssim': e = 0.4 * 0.5 * (torch.exp(-lv) * (mu - yn) ** 2 + lv)
        elif a.loss == 'bnll_ssim': e = 0.4 * 0.5 * (torch.exp(-lv) * (mu - yn) ** 2 + lv) * torch.exp(lv).detach() ** 0.5   # beta-NLL, beta 0.5 (Seitzer et al. 2022)
        else: e = (mu - yn).abs()
        mw = m * CW
        lt = ((e * mw).sum((1, 2)) * w).sum() / (mw.sum((1, 2)) * w).sum().clamp_min(1)
        if a.loss in ('mse_ssim', 'nll_ssim', 'bnll_ssim'): lt = lt + 0.6 * ssim_loss(mu, yn, m)
        lb = torch.zeros((), device=dev)
        if a.bm_w > 0 and (b >= 0).any():
            p = line_pool(bl, r, c); ok = b >= 0
            lb = F.binary_cross_entropy_with_logits(p[ok], b[ok], pos_weight=pw.expand_as(p)[ok])
        return lt, lb

    @torch.no_grad()
    def predict(ix):
        model.eval(); MU, LV, BP, BV = [], [], [], []
        for s in range(0, len(ix), 64):
            t, im, y, r, c, b, w = batch(ix[s:s + 64], False)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                mu, lv, bl = model(t, im)
            mu, lv, bl = mu.float(), lv.float(), bl.float()
            MU.append((mu * TS + TM).cpu().numpy()); LV.append(lv.cpu().numpy()); BP.append(torch.sigmoid(line_pool(bl, r, c)).cpu().numpy())
            BV.append(torch.sigmoid(bl).amax((2, 3)).cpu().numpy())
        return np.concatenate(MU), np.concatenate(LV), np.concatenate(BP), np.concatenate(BV)

    def map_mae(mu, ix):
        y = thick[ix]; m = np.isfinite(y); return float(np.abs(mu - np.nan_to_num(y))[m].mean())

    ck = os.path.join(V3, 'checkpoints', 'odf'); os.makedirs(ck, exist_ok=True); rd = os.path.join(V3, 'results', 'odf'); os.makedirs(rd, exist_ok=True)
    best, bad, hist = 1e9, 0, []; print(f'[{a.tag}] fold {k}: train {len(tr)} val {len(va)} test {len(te)} | arch {a.arch} enc {a.enc} loss {a.loss} bm_w {a.bm_w} box {a.box}', flush=True)
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(tr); t0 = time.time(); sl = sb = 0.0; nb = 0
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            t, im, y, r, c, b, w = batch(perm[s:s + a.batch], True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(t, im)
            lt, lb = losses([o.float() for o in out], y, r, c, b, w); loss = lt + a.bm_w * lb
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            sl += lt.item(); sb += lb.item(); nb += 1
        mu, _, _, _ = predict(va); v = map_mae(mu, va); hist.append(dict(ep=ep + 1, lt=sl / nb, lb=sb / nb, val_map_mae=v))
        print(f'ep {ep + 1:2d} thick {sl / nb:.3f} bm {sb / nb:.3f} | val map MAE {v:.2f} um | {time.time() - t0:.0f}s', flush=True)
        if v < best - 0.01: best, bad = v, 0; torch.save({'model': model.trainable_state() if a.arch == 'ebrlora' else model.state_dict(), 'args': vars(a), 'ep': ep + 1}, os.path.join(ck, f'{a.tag}_fold{k}.pt'))
        else:
            bad += 1
            if bad >= a.patience: break
    model.load_state_dict(torch.load(os.path.join(ck, f'{a.load_tag or a.tag}_fold{k}.pt'), map_location=dev)['model'], strict=a.arch != 'ebrlora')
    box = ((int(rows[te].min()), int(rows[te].max())), (int(cols[te, 0].min()), int(cols[te, 1].max()))) if a.box == 'fixed' else None
    box = box or ((G // 2 - 18, G // 2 + 18), (G // 2 - 18, G // 2 + 18))
    out = {}
    for name, ix in (('val', va), ('test', te)):
        mu, lv, bp, bv = predict(ix); out[name] = dict(rid=T['rid'][ix], mu=mu.astype(np.float16), sd=(np.exp(0.5 * lv) * TS).astype(np.float16), bp=bp.astype(np.float16), bv=bv.astype(np.float16),
                                                        cst=cst_from_mu(mu, ((G // 2 - 18, G // 2 + 18), (G // 2 - 18, G // 2 + 18))), map_mae=map_mae(mu, ix))
    np.savez(os.path.join(rd, f'{a.tag}_fold{k}.npz'), **{f'{s}_{kk}': v for s, d in out.items() for kk, v in d.items()}, hist=json.dumps(hist), bm_use=np.array(BM_USE))
    print(f'ODFDONE {a.tag} fold {k} best val map MAE {best:.2f} | test map MAE {out["test"]["map_mae"]:.2f} um', flush=True)
    if a.arch == 'ebrlora':                       # Amendment 12: tokens of the fine-tuned fold-k tower for every visit (token probe)
        tf = os.path.join(V7, 'cache', 'ir_tokens', f'{a.tag}{k}.npy'); mm = np.lib.format.open_memmap(tf, mode='w+', dtype=np.float16, shape=(N, 196, 1024)); model.eval()
        with torch.no_grad():
            for s_ in range(0, N, 64):
                ix_ = np.arange(s_, min(N, s_ + 64)); _, im_, *_ = batch(ix_, False)
                with torch.autocast('cuda', dtype=torch.bfloat16): t_ = model.tokens(im_)
                mm[ix_] = t_.float().reshape(len(ix_), 1024, 196).transpose(1, 2).cpu().numpy().astype(np.float16)
        mm.flush(); del mm; open(tf + '.done', 'w').write(str(N)); print('TOKDUMP', tf, flush=True)


if __name__ == '__main__':
    main()
