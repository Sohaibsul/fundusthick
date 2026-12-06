"""Stage A novelty (2026-10-21): Vessel-Anchored Matcher (VAM) for OCT <-> IR-fundus retrieval on OLIVES, and re-implemented baselines.

Idea. The en-face projection of an OCT macular cube shows the retinal vessels of the scanned region; the same vessels appear in the
near-infrared (IR) fundus image of the same session, at a position / scale that shifts slightly from visit to visit. A global embedding
(CLIP-style, OCTCube-IR) finds the right eye but mixes up visits of the same eye (patient-level R@1 ~94 % vs visit-level ~32 %).
VAM matches dense vessel features: the en-face feature map is used as a multi-scale template that is cross-correlated with the IR feature
map; the matching score is a soft maximum over positions / scales / orientations. It is trained contrastively with patient-grouped
batches, so the hard negatives are other visits of the same eye. At test time it re-ranks the global model (z-scored scores, fixed equal
weights, chosen before any test result), and the arg-max location shows where the OCT scan lies on the fundus (explainable).

--arch vam       dense multi-scale vessel matching (novel)
--arch clip_enf  baseline: same encoders, global average pooling + InfoNCE, OCT input = en-face (ablation: matching vs en-face input)
--arch clip_mid  baseline: CLIP-style dual encoder on the middle OCT B-scan (Sci Rep 2024 CLIP/CLOOB fundus-OCT; Thesis-1 approach)

Same 5 patient-level folds as the rest of Stage A: train on 3 folds, select the epoch on the validation fold (test_fold + 1) % 5,
test once on the test fold. Writes CUA-Net-v7_novelty/stage_a/results/<tag>_fold<k>.json and <tag>_fold<k>_sim.npz (test similarity matrices)."""
import argparse, json, math, os, random, sys, time
import numpy as np, pandas as pd, timm, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..'))   # this project (CUA-Net-v7_novelty)
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'   # earlier project: read-only inputs (OLIVES index, OCT cache, fine-tuned / zero-shot OCTCube-IR embeddings)
IDX = os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv'); VC = os.path.join(V7, 'cache', 'olives_vam'); OC = os.path.join(V6, 'cache', 'olives_u8_v2')
RES = os.path.join(V7, 'stage_a', 'results'); SIZES = (24, 28, 32, 36, 40)


class PatientGroupedBatches(torch.utils.data.Sampler):
    """Batches of P patients x K visits (copied from stage_a/code/train_align.py, which needs the OCTCube environment)."""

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


class Data(Dataset):
    def __init__(self, rids, arch, train):
        self.rids, self.arch, self.train = list(rids), arch, train

    def __len__(self): return len(self.rids)

    def __getitem__(self, i):
        rid = self.rids[i]; z = np.load(os.path.join(VC, f'{rid}.npz'))
        ir = torch.from_numpy(z['ir']).float().div(255)[None]                                   # (1, 384, 384)
        oc = torch.from_numpy(z['enf']).float().div(255) if self.arch != 'clip_mid' else torch.from_numpy(np.load(os.path.join(OC, f'{rid}.npz'))['oct'][24]).float().div(255)[None]
        if self.train:
            if random.random() < 0.5: ir, oc = ir.flip(2), oc.flip(2)                           # consistent left-right flip keeps the correspondence
            ir = (ir * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1)).clamp(0, 1); oc = (oc * random.uniform(0.85, 1.15)).clamp(0, 1)
            s = random.randint(352, 384); y0, x0 = random.randint(0, 384 - s), random.randint(0, 384 - s)  # IR crop: shift / zoom (the matcher searches positions and scales)
            ir = F.interpolate(ir[None, :, y0:y0 + s, x0:x0 + s], size=(384, 384), mode='bilinear', align_corners=False)[0]
        return {'ir': (ir - 0.45) / 0.25, 'oct': (oc - 0.45) / 0.25, 'rid': rid}


class Enc(nn.Module):
    def __init__(self, in_ch, dim, pool):
        super().__init__(); self.body = timm.create_model('resnet18', pretrained=True, features_only=True, out_indices=(2,), in_chans=in_ch)
        self.proj = nn.Conv2d(128, dim, 1); self.pool = pool

    def forward(self, x):
        f = self.proj(self.body(x)[0])
        return F.normalize(f.mean((2, 3)), dim=1) if self.pool else F.normalize(f, dim=1)


class Model(nn.Module):
    def __init__(self, arch, dim=64):
        super().__init__(); self.arch = arch; g = arch != 'vam'
        self.ir, self.oct = Enc(1, dim, g), Enc(1 if arch == 'clip_mid' else 2, dim, g)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07))); self.pool_t = 0.05

    def score(self, fi, fo, chunk=16):
        """fi: IR features (Ni, D, 48, 48) or (Ni, D); fo: OCT features (No, D, 16, 16) or (No, D) -> (Ni, No) similarity.
        Soft maximum over positions / scales / orientations, accumulated as a running log-sum-exp (same value, low memory)."""
        if self.arch != 'vam': return fi @ fo.t()
        T = [F.interpolate(fo, size=(s, s), mode='bilinear', align_corners=False) / (s * s) for s in SIZES]   # mean cosine over the window
        T = [tt for t in T for tt in (t, t.flip(2), t.flip(3), t.flip(2).flip(3))]                            # scan orientation unknown
        out = []
        for a in range(0, fi.shape[0], chunk):
            acc = None
            for tt in T:
                l = torch.logsumexp(F.conv2d(fi[a:a + chunk], tt).flatten(2) / self.pool_t, 2)
                acc = l if acc is None else torch.logaddexp(acc, l)
            out.append(self.pool_t * acc)
        return torch.cat(out)

    def locate(self, fi, fo):
        """Arg-max position / scale of the OCT template on the IR map (for the heat-map figure)."""
        best = None
        for s in SIZES:
            t = F.interpolate(fo, size=(s, s), mode='bilinear', align_corners=False) / (s * s)
            for fl, tt in (('id', t), ('v', t.flip(2)), ('h', t.flip(3)), ('vh', t.flip(2).flip(3))):
                r = F.conv2d(fi, tt)[0, 0]; v, ix = r.flatten().max(0)
                if best is None or v > best[0]: best = (float(v), s, int(ix) // r.shape[1], int(ix) % r.shape[1], fl, r.detach().cpu().numpy())
        return best


@torch.no_grad()
def features(model, rids, arch, dev):
    model.eval(); FI, FO = [], []
    for b in DataLoader(Data(rids, arch, False), batch_size=32, num_workers=4):
        with torch.autocast('cuda', dtype=torch.float16):
            FI.append(model.ir(b['ir'].to(dev)).float()); FO.append(model.oct(b['oct'].to(dev)).float())
    return torch.cat(FI), torch.cat(FO)


def metrics(sim, pid, n_boot=1000, seed=0):
    """sim: (N, N) IR x OCT; diagonal = true pairs. Pessimistic ties. f2o = rows, o2f = columns."""
    rng = np.random.default_rng(seed); n = sim.shape[0]; out = {'N': n}
    for d, m in (('f2o', sim), ('o2f', sim.t())):
        dg = m.diag().unsqueeze(1); r = ((m >= dg).sum(1) - 1).cpu().numpy(); same = pid[m.argmax(1).cpu().numpy()] == pid
        for k, v in {'R@1': r < 1, 'R@5': r < 5, 'R@10': r < 10, 'MRR': 1.0 / (r + 1), 'patient_R@1': same}.items():
            v = v.astype(float); out[f'{d}_{k}'] = float(v.mean())
            if n_boot: bs = [v[rng.integers(0, n, n)].mean() for _ in range(n_boot)]; out[f'{d}_{k}_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[f'{d}_median_rank'] = float(np.median(r) + 1); out[f'{d}_hits'] = (r < 1).astype(int).tolist()
    out['mean_R@1'] = (out['f2o_R@1'] + out['o2f_R@1']) / 2; return out


def zrow(s): return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-8)


def combine(local, glob, lam=1.0):
    """Fusion: z-score each score matrix per query, s = z(global) + lam * z(local), separately per direction."""
    return zrow(glob) + lam * zrow(local), (zrow(glob.t()) + lam * zrow(local.t())).t()


LAMS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def global_sim(fold, rids):
    """Fine-tuned OCTCube-IR similarities for these visits, from the model whose test fold is `fold` (it never saw these patients)."""
    g = np.load(os.path.join(V6, 'stage_a', 'results_v2', f'a2_test_fold{fold}_emb.npz')); gix = {r: i for i, r in enumerate(g['rids'].tolist())}; ix = [gix[r] for r in rids]
    return torch.from_numpy(g['ir'][ix]).float() @ torch.from_numpy(g['oct'][ix]).float().t()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arch', choices=['vam', 'clip_enf', 'clip_mid'], default='vam'); ap.add_argument('--test_fold', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--batch', type=int, default=32); ap.add_argument('--k', type=int, default=4); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--dim', type=int, default=64); ap.add_argument('--tag', default=None); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max_steps', type=int, default=0); a = ap.parse_args()
    tag = a.tag or a.arch; vf = (a.test_fold + 1) % 5; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    df = pd.read_csv(IDX); tr = df[~df.fold.isin([a.test_fold, vf])].reset_index(drop=True); va = df[df.fold == vf].reset_index(drop=True); te = df[df.fold == a.test_fold].reset_index(drop=True)
    out = os.path.join(V7, 'stage_a', 'checkpoints', f'{tag}_fold{a.test_fold}'); os.makedirs(out, exist_ok=True); os.makedirs(RES, exist_ok=True)
    print(f'[{tag}] fold {a.test_fold}: train {len(tr)} visits / {tr.patient_id.nunique()} patients | val fold {vf}: {len(va)} | test {len(te)} (untouched until the end)', flush=True)
    model = Model(a.arch, a.dim).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sampler = PatientGroupedBatches(tr.patient_id.tolist(), a.batch, a.k, a.seed); steps = len(sampler) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    scaler = torch.amp.GradScaler('cuda'); best, hist, step = -1.0, [], 0; vpid = va.patient_id.values
    for ep in range(a.epochs):
        model.train(); sampler.set_epoch(ep); t0 = time.time(); run = nb = 0
        for b in DataLoader(Data(tr.rid.values, a.arch, True), batch_sampler=sampler, num_workers=6):
            with torch.autocast('cuda', dtype=torch.float16):
                fi, fo = model.ir(b['ir'].to(dev)), model.oct(b['oct'].to(dev))
            s = model.score(fi.float(), fo.float()) * model.logit_scale.exp().clamp(max=100); y = torch.arange(len(s), device=dev)
            loss = (F.cross_entropy(s, y) + F.cross_entropy(s.t(), y)) / 2
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); run += loss.item(); nb += 1; step += 1
            if a.max_steps and step >= a.max_steps: break
        fi, fo = features(model, va.rid.values, a.arch, dev); m = metrics(model.score(fi, fo), vpid, n_boot=0)
        hist.append(dict(epoch=ep + 1, loss=run / max(nb, 1), val_f2o=m['f2o_R@1'], val_o2f=m['o2f_R@1'], sec=time.time() - t0))
        print(f"ep {ep+1}/{a.epochs} loss {run/max(nb,1):.3f} | val R@1 f2o {100*m['f2o_R@1']:.1f} o2f {100*m['o2f_R@1']:.1f} patient {100*m['f2o_patient_R@1']:.1f} | {time.time()-t0:.0f}s", flush=True)
        if m['mean_R@1'] > best: best = m['mean_R@1']; torch.save({'model': model.state_dict(), 'epoch': ep + 1, 'args': vars(a)}, f'{out}/best.pt')
        json.dump(hist, open(f'{out}/history.json', 'w'), indent=1)
        if a.max_steps: break
    # ---- test (once): this model alone, the global fine-tuned OCTCube-IR (same fold model), and the fixed fusion of both
    model.load_state_dict(torch.load(f'{out}/best.pt', map_location=dev, weights_only=False)['model'])
    # fusion weight chosen on the VALIDATION fold (global similarities of the validation visits come from the fold-vf OCTCube-IR model,
    # which never saw those patients); the test fold is not used for this choice
    fi, fo = features(model, va.rid.values, a.arch, dev); vloc = model.score(fi, fo).cpu(); vglob = global_sim(vf, va.rid.values); lam_val = {}
    for lam in LAMS:
        vf2o, vo2f = combine(vloc, vglob, lam); lam_val[lam] = (metrics(vf2o, vpid, n_boot=0)['f2o_R@1'] + metrics(vo2f, vpid, n_boot=0)['o2f_R@1']) / 2
    lam = max(lam_val, key=lambda l: (lam_val[l], -l)); print('fusion weight on validation:', {k: round(100 * v, 1) for k, v in lam_val.items()}, '-> lam', lam, flush=True)
    fi, fo = features(model, te.rid.values, a.arch, dev); loc = model.score(fi, fo).cpu(); glob = global_sim(a.test_fold, te.rid.values); pid = te.patient_id.values
    f2o, o2f = combine(loc, glob, lam); res = dict(tag=tag, arch=a.arch, fold=a.test_fold, best_val_mean_R1=best, best_epoch=int(np.argmax([h['val_f2o'] + h['val_o2f'] for h in hist]) + 1), N=len(te),
                                                   fusion_lambda=lam, fusion_lambda_val={str(k): v for k, v in lam_val.items()})
    e1, e2 = combine(loc, glob, 1.0); m1, m2 = metrics(e1, pid, n_boot=0), metrics(e2, pid, n_boot=0); res['fused_equal_weight'] = {'f2o_R@1': m1['f2o_R@1'], 'o2f_R@1': m2['o2f_R@1']}
    res['alone'] = metrics(loc, pid); res['global_finetuned'] = metrics(glob, pid)
    mf, mo = metrics(f2o, pid), metrics(o2f, pid); res['fused'] = {**{k: v for k, v in mf.items() if k.startswith('f2o')}, **{k: v for k, v in mo.items() if k.startswith('o2f')}, 'N': len(te)}
    res['fused']['mean_R@1'] = (res['fused']['f2o_R@1'] + res['fused']['o2f_R@1']) / 2
    json.dump(res, open(os.path.join(RES, f'{tag}_fold{a.test_fold}.json'), 'w')); np.savez(os.path.join(RES, f'{tag}_fold{a.test_fold}_sim.npz'), rids=te.rid.values, local=loc.numpy(), glob=glob.numpy())
    for k in ('alone', 'global_finetuned', 'fused'):
        r = res[k]; print(f"TEST fold {a.test_fold} {k:17s} R@1 f2o {100*r['f2o_R@1']:.1f} o2f {100*r['o2f_R@1']:.1f} | R@5 {100*r['f2o_R@5']:.1f} | patient {100*r['f2o_patient_R@1']:.1f}", flush=True)
    print('VAMDONE', flush=True)


if __name__ == '__main__':
    main()
