"""VA-OCTCube (Stage A novelty inside the base model, 2026-10-21): OCTCube-IR with a vessel-anchored dense matching head,
trained jointly with its global contrastive objective.

Architecture changes to OCTCube-IR (base: 3D ViT-L OCT tower + ViT-L IR tower, global embeddings, SigLIP):
  1. IR tower -> dense vessel map: the patch tokens of the IR ViT (14 x 14 x 1024) are projected (1x1) and upsampled to 56 x 56,
     fused with a light high-resolution conv stem of the IR image (stride 4) -> F_ir (64 x 56 x 56, L2-normalised per location).
  2. OCT side -> en-face vessel branch: the OCT input volume (1 x 54 x 256 x 256) is projected over depth (full and deeper half,
     per-B-scan normalisation) inside the model -> 2 x 128 x 128 -> ResNet-18 stem (layer 2) -> F_oct (64 x 16 x 16).
  3. Vessel-anchored matching: F_oct is a multi-scale (5 scales), 4-orientation template correlated over F_ir; soft maximum over
     positions = local score. Loss = SigLIP(global) + InfoNCE(local), both through GradCache, so the IR ViT itself learns to serve
     the dense vessel matching (multi-task fine-tuning of the base model).
  4. Retrieval score = z(global) + lam * z(local) per query; lam chosen on the validation fold.
Recipe identical to the v6 Stage A final model (SigLIP, batch 64 via GradCache chunk 4, lr 1e-5, last 4 OCT / 8 IR blocks, hard
negatives from epoch 4, 12 epochs, patience 4, same 5 patient folds), so the comparison with v6 isolates the architecture.
Writes CUA-Net-v7_novelty/stage_a/results/va_octcube_fold<k>.json (+ _sim.npz). Needs the OCTCube venv (flash-attn)."""
import argparse, json, math, os, random, sys, time
import numpy as np, torch, timm
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'
os.environ.setdefault('OLIVES_INDEX', os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')); os.environ.setdefault('OLIVES_CACHE', os.path.join(V6, 'cache', 'olives_u8_v2'))
sys.path.insert(0, os.path.join(V6, 'stage_a', 'code'))
from octcube_common import build_model, load_index, CachedOLIVES  # noqa: E402
from train_align import set_trainable, RandContext, PatientGroupedBatches, loss_fn  # noqa: E402
RES = os.path.join(V7, 'stage_a', 'results'); SIZES = (28, 33, 37, 42, 46)


def cbr(i, o, s=1): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))   # GroupNorm: GradCache chunks are 4 samples


class VAHead(nn.Module):
    """New parameters: IR dense branch (on the IR ViT tokens + high-res stem), OCT en-face branch, matcher temperature."""

    def __init__(self, dim=64):
        super().__init__()
        self.tok = nn.Conv2d(1024, dim, 1); self.ir_stem = nn.Sequential(cbr(3, 32, 2), cbr(32, 32, 2)); self.ir_fuse = nn.Sequential(cbr(dim + 32, dim), nn.Conv2d(dim, dim, 1))
        self.enf = timm.create_model('resnet18', pretrained=True, features_only=True, out_indices=(2,), in_chans=2); self.enf_proj = nn.Conv2d(128, dim, 1)
        self.local_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07))); self.pool_t = 0.05

    def ir_map(self, tokens, ir):
        b, n, c = tokens.shape; h = int(round(n ** 0.5)); t = self.tok(tokens.transpose(1, 2).reshape(b, c, h, h))
        s = self.ir_stem(ir); t = F.interpolate(t, size=s.shape[-2:], mode='bilinear', align_corners=False)
        return F.normalize(self.ir_fuse(torch.cat([t, s], 1)), dim=1)

    def oct_map(self, vol):
        v = vol[:, 0].float()                                                                  # (B, T, depth, width)
        maps = []
        for m in (v.mean(2), v[:, :, v.shape[2] // 2:].mean(2)):                               # (B, T, width)
            m = (m - m.mean(2, keepdim=True)) / (m.std(2, keepdim=True) + 1e-6); maps.append(m.clamp(-3, 3) / 3)
        e = F.interpolate(torch.stack(maps, 1), size=(128, 128), mode='bilinear', align_corners=False)
        return F.normalize(self.enf_proj(self.enf(e)[0]), dim=1)

    def score(self, fi, fo, chunk=16):
        # templates are built one size at a time (all 20 at once need ~3 GB for 600 validation visits); same sum, same order as before.
        # fi may live on the CPU (validation): query chunks are moved to the template device.
        acc = [None] * ((fi.shape[0] + chunk - 1) // chunk)
        for s in SIZES:
            t = F.interpolate(fo, size=(s, s), mode='bilinear', align_corners=False) / (s * s)
            for tt in (t, t.flip(2), t.flip(3), t.flip(2).flip(3)):
                for j, a in enumerate(range(0, fi.shape[0], chunk)):
                    l = torch.logsumexp(F.conv2d(fi[a:a + chunk].to(tt.device, non_blocking=True), tt).flatten(2) / self.pool_t, 2); acc[j] = l if acc[j] is None else torch.logaddexp(acc[j], l)
        return self.pool_t * torch.cat(acc)


def encode(model, head, octs, irs):
    """Global OCT / IR embeddings exactly as OCTCube-IR computes them, plus the two dense maps of the new head."""
    eo = model.encode_image(octs)
    txt = model.text; hid = txt.forward_features(irs, hidden_states=True); last = hid[-1]
    ei = txt.head(txt.fc_norm(last[:, 1:, :].mean(dim=1)))                                     # = VisionTransformer_Flash.forward (global_pool)
    return eo, ei, head.oct_map(octs), head.ir_map(last[:, 1:, :], irs)


def zrow(s): return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-8)


def fuse(glob, loc, lam): return zrow(glob) + lam * zrow(loc), (zrow(glob.t()) + lam * zrow(loc.t())).t()


def r1(sim, d):
    m = sim if d == 'f2o' else sim.t(); dg = m.diag().unsqueeze(1); r = ((m >= dg).sum(1) - 1); return (r < 1).float()


@torch.no_grad()
def dense_eval(model, head, rids, dev):
    model.eval(); head.eval(); G_o, G_i, Fo, Fi = [], [], [], []
    for b in DataLoader(CachedOLIVES(rids), batch_size=4, num_workers=4):
        with torch.autocast('cuda', dtype=torch.float16):
            eo, ei, fo, fi = encode(model, head, b['oct'].to(dev), b['ir'].to(dev))
        G_o.append(F.normalize(eo.float(), dim=-1)); G_i.append(F.normalize(ei.float(), dim=-1)); Fo.append(fo.float()); Fi.append(fi.float().cpu())   # dense IR maps kept on the CPU (~1.4 GB for 600 visits)
    glob = torch.cat(G_i) @ torch.cat(G_o).t(); loc = head.score(torch.cat(Fi), torch.cat(Fo)); return glob.cpu(), loc.cpu()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--test_fold', type=int, required=True); ap.add_argument('--local_w', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--chunk', type=int, default=4); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--head_lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.044); ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--patience', type=int, default=4); ap.add_argument('--hardneg_from', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--tag', default='va_octcube'); a = ap.parse_args()
    vf = (a.test_fold + 1) % 5; out = os.path.join(V7, 'stage_a', 'checkpoints', f'{a.tag}_fold{a.test_fold}'); os.makedirs(out, exist_ok=True); os.makedirs(RES, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    df = load_index(); tr = df[~df.fold.isin([a.test_fold, vf])].reset_index(drop=True); va = df[df.fold == vf].reset_index(drop=True); te = df[df.fold == a.test_fold].reset_index(drop=True)
    if a.val_limit: va = va.iloc[:a.val_limit]; te = te.iloc[:a.val_limit]
    print(f'[{a.tag}] fold {a.test_fold}: train {len(tr)} / {tr.patient_id.nunique()} patients | val fold {vf}: {len(va)} | test {len(te)} untouched until the end', flush=True)
    model, _ = build_model(None, dev); set_trainable(model, 4, 8)
    head = VAHead().to(dev); bias = nn.Parameter(torch.tensor(-10.0, device=dev))
    with torch.no_grad(): model.logit_scale.fill_(math.log(10.0))
    base_p = [p for p in model.parameters() if p.requires_grad] + [bias]; names = [k for k, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': base_p, 'lr': a.lr}, {'params': list(head.parameters()), 'lr': a.head_lr}], weight_decay=a.wd)
    spe = len(tr) // a.batch; total = spe * a.epochs; warm = max(1, spe // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ds = CachedOLIVES(tr.rid.tolist()); grouped = PatientGroupedBatches(tr.patient_id.tolist(), a.batch, 4, a.seed); state = dict(epoch=0, best=-1.0, bad=0, hist=[]); vpid = va.patient_id.values
    save = lambda path, extra: (torch.save(dict(trainable={k: v.detach().cpu() for k, v in model.state_dict().items() if k in names or k == 'logit_scale'}, head=head.state_dict(), bias=float(bias), args=vars(a), **extra), path + '.tmp'), os.replace(path + '.tmp', path))
    for ep in range(a.epochs):
        model.train(); head.train(); head.enf.apply(lambda m: m.eval() if isinstance(m, nn.BatchNorm2d) else None); t0 = time.time(); run = nb = 0   # ImageNet BN statistics kept (4-sample chunks)
        if ep + 1 >= a.hardneg_from: grouped.set_epoch(ep); dl = DataLoader(ds, batch_sampler=grouped, num_workers=4)
        else: g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep); dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, generator=g, num_workers=4)
        for b in dl:
            octs, irs = b['oct'], b['ir']; n = len(octs); chunks = [slice(s, min(s + a.chunk, n)) for s in range(0, n, a.chunk)]; R, rngs = [[], [], [], []], []
            with torch.no_grad():
                for c in chunks:
                    rngs.append(RandContext())
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        for lst, t in zip(R, encode(model, head, octs[c].to(dev, non_blocking=True), irs[c].to(dev, non_blocking=True))): lst.append(t.float())
            ro, ri, fo, fi = [torch.cat(x).requires_grad_() for x in R]
            gl = loss_fn(F.normalize(ro, dim=-1), F.normalize(ri, dim=-1), 'siglip', model.logit_scale, bias)
            s = head.score(fi, fo) * head.local_scale.exp().clamp(max=100); y = torch.arange(n, device=dev); ll = (F.cross_entropy(s, y) + F.cross_entropy(s.t(), y)) / 2
            loss = gl + a.local_w * ll; opt.zero_grad(set_to_none=True); loss.backward(); grads = [x.grad for x in (ro, ri, fo, fi)]
            for c, rc in zip(chunks, rngs):
                with rc:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        outs = [t.float() for t in encode(model, head, octs[c].to(dev, non_blocking=True), irs[c].to(dev, non_blocking=True))]
                    torch.autograd.backward(outs, [g_[c] for g_ in grads])
            torch.nn.utils.clip_grad_norm_(base_p + list(head.parameters()), 1.0); opt.step(); sched.step()
            with torch.no_grad(): model.logit_scale.clamp_(0, math.log(100))
            run += loss.item(); nb += 1
            if nb % 5 == 0: print(f'  ep {ep+1} step {nb}/{len(dl)} loss {run/nb:.4f} (global {gl.item():.3f} local {ll.item():.3f}) {time.time()-t0:.0f}s', flush=True)
            if a.max_steps and nb >= a.max_steps: break
        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()                                   # free the gradients before the dense validation
        glob, loc = dense_eval(model, head, va.rid.tolist(), dev); lam_val = {}
        for lam in (0.0, 0.1, 0.25, 0.5, 1.0):
            f2o, o2f = fuse(glob, loc, lam); lam_val[lam] = float((r1(f2o, 'f2o').mean() + r1(o2f, 'o2f').mean()) / 2)
        lam = max(lam_val, key=lambda l: (lam_val[l], -l)); score = lam_val[lam]
        rec = dict(epoch=ep + 1, loss=run / max(nb, 1), val_global=lam_val[0.0], val_fused=score, lam=lam, val_local_f2o=float(r1(loc, 'f2o').mean()), sec=time.time() - t0); state['hist'].append(rec)
        print(f"EPOCH {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['sec']:.0f}s peakGB {torch.cuda.max_memory_allocated()/1e9:.2f} | val mean R@1 global {100*lam_val[0.0]:.1f} | local f2o {100*rec['val_local_f2o']:.1f} | fused {100*score:.1f} (lam {lam})", flush=True)
        if score > state['best']: state['best'], state['bad'] = score, 0; save(f'{out}/best.pt', dict(epoch=ep + 1, lam=lam, lam_val=lam_val)); print(f'  -> new best val fused mean R@1 {100*score:.2f}', flush=True)
        else: state['bad'] += 1
        json.dump(state['hist'], open(f'{out}/history.json', 'w'), indent=1)
        if a.max_steps or state['bad'] >= a.patience: break
    ck = torch.load(f'{out}/best.pt', map_location='cpu', weights_only=False); model.load_state_dict(ck['trainable'], strict=False); head.load_state_dict(ck['head']); lam = ck['lam']
    glob, loc = dense_eval(model, head, te.rid.tolist(), dev); f2o, o2f = fuse(glob, loc, lam); pid = te.patient_id.values
    res = dict(tag=a.tag, fold=a.test_fold, N=len(te), best_epoch=ck['epoch'], fusion_lambda=lam, lam_val={str(k): v for k, v in ck['lam_val'].items()})
    for k, (sf, so) in {'va_global_only': (glob, glob), 'va_local_only': (loc, loc), 'va_fused': (f2o, o2f)}.items():
        hf, ho = r1(sf, 'f2o'), r1(so, 'o2f'); same = pid[sf.argmax(1).numpy()] == pid
        res[k] = dict(f2o_R1=float(hf.mean()), o2f_R1=float(ho.mean()), f2o_hits=hf.int().tolist(), o2f_hits=ho.int().tolist(), f2o_patient_R1=float(same.mean()))
    json.dump(res, open(os.path.join(RES, f'{a.tag}_fold{a.test_fold}.json'), 'w')); np.savez(os.path.join(RES, f'{a.tag}_fold{a.test_fold}_sim.npz'), rids=te.rid.values, glob=glob.numpy(), local=loc.numpy())
    for k in ('va_global_only', 'va_local_only', 'va_fused'): print(f"TEST fold {a.test_fold} {k:15s} R@1 f2o {100*res[k]['f2o_R1']:.1f} o2f {100*res[k]['o2f_R1']:.1f} | patient {100*res[k]['f2o_patient_R1']:.1f}", flush=True)
    print('VAOCTCUBEDONE', flush=True)


if __name__ == '__main__':
    main()
