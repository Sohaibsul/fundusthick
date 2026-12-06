"""Stage A v6: fine-tune OCTCube-IR on OLIVES (OCT volume <-> IR fundus) with large contrastive batches on a 10 GB GPU.

Changes against v4 (finetune_octcube_ir.py / full_finetune_hardneg.py):
  * deduplicated eye-visit records and true patient ids (common/olives_index.py)
  * GradCache (Gao et al., 2021): the loss sees the full batch (e.g. 64 pairs = 63 negatives per query) while
    activations are kept for one small chunk at a time; dropout / drop-path randomness is replayed exactly
  * loss: CLIP InfoNCE or SigLIP sigmoid loss (Zhai et al., 2023)
  * optional patient-grouped batches after a warm-up (same-patient visits as hard negatives), now duplicate-free
  * fp32 master weights for the whole run (v4 cast the model to fp16 and back at every evaluation)
  * model selection on a separate validation fold; the test fold is never read here
  * checkpoints hold only trainable tensors (~0.5 GB instead of 2.4 GB); latest.pt resumes the run exactly
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octcube_common import build_model, load_index, CachedOLIVES, embed, retrieval_metrics, fmt  # noqa: E402

HEAD_KEYS = ('norm.', 'fc_norm.', 'fc_aggregate_cls.', 'aggregate_cls_norm.', 'head.')


def set_trainable(model, n_vis, n_txt):
    """Same rule as v4 set_trainable_params_asymmetric: last N blocks of each tower + post-block heads + logit_scale."""
    for p in model.parameters(): p.requires_grad = False
    for tower, n in ((model.visual, n_vis), (model.text, n_txt)):
        ids = {int(k.split('.')[1]) for k, _ in tower.named_parameters() if k.startswith('blocks.')}; keep = set(range(max(ids) - n + 1, max(ids) + 1)) if n > 0 else set()
        for k, p in tower.named_parameters():
            if (k.startswith('blocks.') and int(k.split('.')[1]) in keep) or k.startswith(HEAD_KEYS): p.requires_grad = True
    model.logit_scale.requires_grad = True


class RandContext:
    """Captures CPU and CUDA RNG state so the gradient pass replays the exact same dropout / drop-path masks."""

    def __init__(self):
        self.cpu = torch.get_rng_state(); self.cuda = torch.cuda.get_rng_state()

    def __enter__(self):
        self.fork = torch.random.fork_rng(devices=[torch.cuda.current_device()], enabled=True); self.fork.__enter__()
        torch.set_rng_state(self.cpu); torch.cuda.set_rng_state(self.cuda)

    def __exit__(self, *exc):
        self.fork.__exit__(*exc)


class PatientGroupedBatches(Sampler):
    """Batches of P patients x K visits (K distinct eye-visits per patient)."""

    def __init__(self, patients, batch, k, seed):
        self.by = {}
        for i, p in enumerate(patients): self.by.setdefault(p, []).append(i)
        self.batch, self.k, self.seed, self.n, self.epoch = batch, k, seed, len(patients), 0

    def set_epoch(self, e): self.epoch = e

    def __len__(self): return self.n // self.batch

    def __iter__(self):
        rng = random.Random(self.seed * 1000 + self.epoch); pools = {p: rng.sample(v, len(v)) for p, v in self.by.items()}
        for _ in range(len(self)):
            b = []
            while len(b) < self.batch:
                el = [p for p, v in pools.items() if v]
                if not el: return
                p = rng.choice(el); take = min(self.k, len(pools[p]), self.batch - len(b)); b += [pools[p].pop() for _ in range(take)]
            yield b


def loss_fn(o, i, kind, scale, bias):
    """o, i: L2-normalised (B, D). Pair j is the only positive of row j (records are unique eye-visits)."""
    logits = scale.exp() * i @ o.t()
    if kind == 'infonce':
        y = torch.arange(len(o), device=o.device); return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2
    z = logits + bias; lab = 2 * torch.eye(len(o), device=o.device) - 1           # +1 on the diagonal, -1 elsewhere
    return -F.logsigmoid(lab * z).sum() / len(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_fold', type=int, required=True); ap.add_argument('--val_fold', type=int, default=None)
    ap.add_argument('--loss', choices=['infonce', 'siglip'], default='infonce'); ap.add_argument('--batch', type=int, default=64); ap.add_argument('--chunk', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--wd', type=float, default=0.044); ap.add_argument('--warmup', type=float, default=0.5, help='epochs')
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--patience', type=int, default=4); ap.add_argument('--unfreeze_vis', type=int, default=4); ap.add_argument('--unfreeze_txt', type=int, default=8)
    ap.add_argument('--hardneg_from', type=int, default=0, help='epoch (1-based) from which batches are patient-grouped; 0 = never'); ap.add_argument('--k_per_patient', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--max_steps', type=int, default=0, help='smoke test'); ap.add_argument('--val_limit', type=int, default=0, help='smoke test')
    ap.add_argument('--aug', action='store_true', help='laterality-safe augmentation of the training pairs (octcube_common.CachedOLIVES)')
    ap.add_argument('--split', choices=['folds', 'v4'], default='folds', help='v4: train on the old v4 train patients, select on the old v4 validation patients (head-to-head with the v4 checkpoints); test_fold is ignored')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); a.val_fold = (a.test_fold + 1) % 5 if a.val_fold is None else a.val_fold
    os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(f'{a.out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{a.out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    df = load_index()
    if a.split == 'v4': tr = df[df.v4_split.isin(['train', 'train_new'])].reset_index(drop=True); va = df[df.v4_split == 'val']   # index v2 adds *_new rows; val gallery stays the 351
    else: tr = df[~df.fold.isin([a.test_fold, a.val_fold])].reset_index(drop=True); va = df[df.fold == a.val_fold]
    if a.val_limit: va = va.iloc[:a.val_limit]
    print(f'split {a.split} | train {len(tr)} visits / {tr.patient_id.nunique()} patients | val: {len(va)} / {va.patient_id.nunique()}' + (f' (fold {a.val_fold}) | test fold {a.test_fold} untouched' if a.split == 'folds' else ' (old v4 validation patients)'), flush=True)

    model, _ = build_model(None, dev); set_trainable(model, a.unfreeze_vis, a.unfreeze_txt)
    bias = nn.Parameter(torch.tensor(-10.0, device=dev)) if a.loss == 'siglip' else None
    if a.loss == 'siglip':
        with torch.no_grad(): model.logit_scale.fill_(math.log(10.0))   # SigLIP initialisation t=10, b=-10
    params = [p for p in model.parameters() if p.requires_grad] + ([bias] if bias is not None else [])
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    print(f'trainable {sum(p.numel() for p in params):,} / {sum(p.numel() for p in model.parameters()):,}', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    ds = CachedOLIVES(tr.rid.tolist(), augment=a.aug); steps_per_epoch = len(tr) // a.batch; total = steps_per_epoch * a.epochs; warm = max(1, int(a.warmup * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    grouped = PatientGroupedBatches(tr.patient_id.tolist(), a.batch, a.k_per_patient, a.seed)
    state = dict(epoch=0, best=-1.0, bad=0, hist=[])
    lp = f'{a.out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location='cpu', weights_only=False); model.load_state_dict(ck['trainable'], strict=False); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        if bias is not None: bias.data.fill_(ck['bias'])
        state = ck['state']; torch.set_rng_state(ck['rng_cpu']); torch.cuda.set_rng_state(ck['rng_cuda']); random.setstate(ck['rng_py']); print('RESUMED after epoch', state['epoch'], flush=True)

    def save(path, extra):
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names or k == 'logit_scale'}
        obj = dict(trainable=sd, bias=float(bias) if bias is not None else None, args=vars(a), **extra); torch.save(obj, path + '.tmp'); os.replace(path + '.tmp', path)

    for ep in range(state['epoch'], a.epochs):
        model.train(); t0 = time.time(); run, nb = 0.0, 0
        if a.hardneg_from and ep + 1 >= a.hardneg_from:
            grouped.set_epoch(ep); dl = DataLoader(ds, batch_sampler=grouped, num_workers=a.workers, persistent_workers=False)
        else:
            g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep); dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, generator=g, num_workers=a.workers)
        for b in dl:
            octs, irs = b['oct'], b['ir']; n = len(octs); chunks = [slice(s, min(s + a.chunk, n)) for s in range(0, n, a.chunk)]
            # 1) representation pass without graph, remembering RNG state per chunk
            reps_o, reps_i, rngs = [], [], []
            with torch.no_grad():
                for c in chunks:
                    rngs.append(RandContext())
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        reps_o.append(model.encode_image(octs[c].to(dev, non_blocking=True)).float()); reps_i.append(model.encode_text(irs[c].to(dev, non_blocking=True)).float())
            ro = torch.cat(reps_o).requires_grad_(); ri = torch.cat(reps_i).requires_grad_()
            # 2) full-batch loss and gradients w.r.t. the representations (and logit_scale / bias directly)
            loss = loss_fn(F.normalize(ro, dim=-1), F.normalize(ri, dim=-1), a.loss, model.logit_scale, bias)
            opt.zero_grad(set_to_none=True); loss.backward()
            go, gi = ro.grad, ri.grad
            # 3) chunk-wise recompute with graph, replaying RNG, and push the cached gradients through the encoders
            for c, rc in zip(chunks, rngs):
                with rc:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        eo = model.encode_image(octs[c].to(dev, non_blocking=True)).float(); ei = model.encode_text(irs[c].to(dev, non_blocking=True)).float()
                    torch.autograd.backward([eo, ei], [go[c], gi[c]])
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            with torch.no_grad(): model.logit_scale.clamp_(0, math.log(100))
            run += loss.item(); nb += 1
            if nb % 5 == 0: print(f'  ep {ep+1} step {nb}/{len(dl)} loss {run/nb:.4f} scale {model.logit_scale.exp().item():.1f} {time.time()-t0:.0f}s', flush=True)
            if a.max_steps and nb >= a.max_steps: break
        oe, ie = embed(model, va.rid.tolist(), dev); m = retrieval_metrics(oe, ie, va.patient_id.tolist(), n_boot=200)
        score = m['plain_mean_R@1']; rec = dict(epoch=ep + 1, loss=run / max(nb, 1), sec=time.time() - t0, **{k: v for k, v in m.items() if not k.endswith('_ci')}); state['hist'].append(rec)
        print(f'EPOCH {ep+1}/{a.epochs} loss {run/max(nb,1):.4f} {time.time()-t0:.0f}s peakGB {torch.cuda.max_memory_allocated()/1e9:.2f} | val {fmt(m)}', flush=True)
        if score > state['best']:
            state['best'], state['bad'] = score, 0; save(f'{a.out}/best.pt', dict(epoch=ep + 1, val=m)); print(f'  -> new best val mean R@1 {100*score:.2f}', flush=True)
        else: state['bad'] += 1
        state['epoch'] = ep + 1; json.dump(state['hist'], open(f'{a.out}/history.json', 'w'), indent=1)
        save(lp, dict(opt=opt.state_dict(), sched=sched.state_dict(), state=state, rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), rng_py=random.getstate()))
        if a.max_steps: break
        if state['bad'] >= a.patience: print('early stop', flush=True); break
    if not a.max_steps: open(f'{a.out}/DONE', 'w').write(str(state['best']))
    print('TRAINDONE best val mean R@1', state['best'], flush=True)


if __name__ == '__main__':
    main()
