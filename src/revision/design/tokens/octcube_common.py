"""Shared Stage A pieces: OCTCube-IR model loading, cached OLIVES dataset, retrieval metrics.

Model code is the v4 OCTCubeM checkout (read only). The open_clip package there has a broken
__init__ import chain, so (as in v4) a bare package shim is registered, here with an absolute path
so scripts can run from any working directory.
"""
import json, os, sys, types
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shim'))
COEM = '/mnt/cuanet/folder2/disk2/ext/OCTCubeM/retinal-COEM/src'
CKPT_DIR = '/mnt/cuanet/folder2/disk2/ext/OCTCubeM_ckpt'
CONFIG = os.path.join(COEM, 'open_clip/model_configs/vit_large_patch16_retFound-vit_large_patch16_OCTCube.json')
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
INDEX = os.environ.get('OLIVES_INDEX', os.path.join(V6, 'common', 'splits', 'olives_index.csv'))   # v2: olives_index_v2.csv
CACHE = os.environ.get('OLIVES_CACHE', os.path.join(V6, 'cache', 'olives_u8'))                      # v2: olives_u8_v2
NUM_FRAMES, OCT_SIZE = 54, 256
IMN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); IMN_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

if 'open_clip' not in sys.modules:
    pkg = types.ModuleType('open_clip'); pkg.__path__ = [os.path.join(COEM, 'open_clip')]; sys.modules['open_clip'] = pkg
sys.path.insert(0, COEM)
from open_clip.model import CustomTextCLIP  # noqa: E402


def build_model(checkpoint=os.path.join(CKPT_DIR, 'mm_octcube_ir.pt'), device='cuda'):
    """Base OCTCube-IR weights, then optionally a fine-tuned state on top.
    Accepts the original release ('state_dict'), v4 fine-tunes ('model_state', full) and v6 files ('trainable', partial)."""
    cfg = json.load(open(CONFIG)); vc, tc = dict(cfg['vision_cfg']), dict(cfg['text_cfg'])
    vc.pop('model_ckpt', None); tc.pop('model_ckpt', None); vc['num_frames'] = NUM_FRAMES
    model = CustomTextCLIP(embed_dim=cfg['embed_dim'], vision_cfg=vc, text_cfg=tc)
    base = torch.load(os.path.join(CKPT_DIR, 'mm_octcube_ir.pt'), map_location='cpu', weights_only=False, mmap=True)  # mmap keeps RAM low
    sd = {k.replace('module.', '', 1): v for k, v in base['state_dict'].items()}; del base
    model.load_state_dict(sd, strict=False); del sd
    extra = {}
    if checkpoint and os.path.basename(checkpoint) != 'mm_octcube_ir.pt':
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if 'trainable' in ck:
            missing, unexpected = model.load_state_dict(ck['trainable'], strict=False); assert not unexpected, unexpected
            extra = {k: v for k, v in ck.items() if k != 'trainable'}
        else:
            st = ck.get('model_state', ck.get('state_dict')); st = {k.replace('module.', '', 1): v for k, v in st.items()}
            missing, unexpected = model.load_state_dict(st, strict=False); assert not unexpected, unexpected
        del ck
    return model.to(device=device, dtype=torch.float32), extra


def load_index():
    return pd.read_csv(INDEX)


class CachedOLIVES(Dataset):
    """Same tensors as v4 OCTCubeIRDataset(augment=False), read from the uint8 cache.
    augment=True (training only): mild, laterality-safe augmentation, no flips (a mirrored IR image with an un-mirrored OCT volume,
    as in v4, breaks the pairing). IR: random crop of 85-100 % area resized back, rotation +-10 deg, brightness/contrast 0.8-1.2.
    OCT: one random in-plane affine for all slices (rotation +-5 deg, shift +-5 %), brightness/contrast 0.9-1.1."""

    def __init__(self, rids, augment=False):
        self.rids = list(rids); self.augment = augment

    def __len__(self):
        return len(self.rids)

    def __getitem__(self, i):
        rid = self.rids[i]; z = np.load(os.path.join(CACHE, f'{rid}.npz'))
        oct_ = torch.from_numpy(z['oct']).float().div_(255); ir = torch.from_numpy(z['ir']).permute(2, 0, 1).float().div_(255)
        if self.augment:
            import random, torchvision.transforms.functional as TF
            a, s = random.uniform(-5, 5), OCT_SIZE * 0.05
            oct_ = TF.affine(oct_.unsqueeze(1), angle=a, translate=[int(random.uniform(-s, s)), int(random.uniform(-s, s))], scale=1.0, shear=[0.0]).squeeze(1)
            c, b = random.uniform(0.9, 1.1), random.uniform(-0.05, 0.05); oct_ = ((oct_ - oct_.mean()) * c + oct_.mean() + b).clamp(0, 1)
            fr = random.uniform(0.85, 1.0) ** 0.5; cs = int(224 * fr); y0, x0 = random.randint(0, 224 - cs), random.randint(0, 224 - cs)
            ir = F.interpolate(ir[:, y0:y0 + cs, x0:x0 + cs][None], size=(224, 224), mode='bilinear', align_corners=False, antialias=True)[0]
            ir = TF.rotate(ir, random.uniform(-10, 10), interpolation=TF.InterpolationMode.BILINEAR)
            ir = TF.adjust_contrast(TF.adjust_brightness(ir, random.uniform(0.8, 1.2)), random.uniform(0.8, 1.2)).clamp(0, 1)
        vol = F.interpolate(oct_.unsqueeze(0).unsqueeze(0), size=(NUM_FRAMES, OCT_SIZE, OCT_SIZE), mode='trilinear', align_corners=False)[0]   # (1,T,256,256)
        ir = (ir - IMN_MEAN) / IMN_STD
        return {'oct': vol, 'ir': ir, 'rid': rid}


@torch.no_grad()
def embed(model, rids, device='cuda', batch_size=4, workers=4):
    """L2-normalised OCT and IR embeddings (autocast fp16, fp32 master weights untouched)."""
    model.eval(); dl = torch.utils.data.DataLoader(CachedOLIVES(rids), batch_size=batch_size, shuffle=False, num_workers=workers)
    O, I = [], []
    for b in dl:
        with torch.autocast('cuda', dtype=torch.float16):
            O.append(model.encode_image(b['oct'].to(device), normalize=True).float().cpu()); I.append(model.encode_text(b['ir'].to(device), normalize=True).float().cpu())
    return F.normalize(torch.cat(O), dim=-1), F.normalize(torch.cat(I), dim=-1)


def ranks(sim):
    """0-based rank of the true match (diagonal) for each query row; ties count against the query (pessimistic)."""
    d = sim.diag().unsqueeze(1); return ((sim >= d).sum(1) - 1).cpu().numpy()


def dual_softmax(sim, t=0.05):
    return F.softmax(sim / t, dim=0) * F.softmax(sim / t, dim=1)


def retrieval_metrics(oct_e, ir_e, patients, n_boot=1000, seed=0):
    """Fundus(IR)->OCT and OCT->fundus: R@1/5/10, MRR, median/mean rank, patient-level R@1, with query-bootstrap 95 % CI; plain and dual-softmax."""
    sim = ir_e @ oct_e.t(); n = sim.shape[0]; pid = np.asarray(patients); rng = np.random.default_rng(seed); out = {'N': n, 'chance_R@1': 1.0 / n}
    for name, s in (('plain', sim), ('dsl', dual_softmax(sim))):
        for d, m in (('f2o', s), ('o2f', s.t())):
            r = ranks(m); top = m.argmax(1).cpu().numpy(); same = pid[top] == pid
            vals = {'R@1': (r < 1), 'R@5': (r < 5), 'R@10': (r < 10), 'MRR': 1.0 / (r + 1), 'patient_R@1': same}
            for k, v in vals.items():
                v = v.astype(float); bs = [v[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
                out[f'{name}_{d}_{k}'] = float(v.mean()); out[f'{name}_{d}_{k}_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            out[f'{name}_{d}_median_rank'] = float(np.median(r) + 1); out[f'{name}_{d}_mean_rank'] = float(r.mean() + 1)
        out[f'{name}_mean_R@1'] = (out[f'{name}_f2o_R@1'] + out[f'{name}_o2f_R@1']) / 2
    return out


def fmt(m, name='plain'):
    g = lambda k: m[f'{name}_{k}']
    return (f"N={m['N']} chance={100*m['chance_R@1']:.2f}% | {name} f2o R@1 {100*g('f2o_R@1'):.1f} [{100*g('f2o_R@1_ci')[0]:.1f},{100*g('f2o_R@1_ci')[1]:.1f}] R@5 {100*g('f2o_R@5'):.1f} R@10 {100*g('f2o_R@10'):.1f} MRR {g('f2o_MRR'):.3f} medR {g('f2o_median_rank'):.0f}"
            f" | o2f R@1 {100*g('o2f_R@1'):.1f} [{100*g('o2f_R@1_ci')[0]:.1f},{100*g('o2f_R@1_ci')[1]:.1f}] R@5 {100*g('o2f_R@5'):.1f} R@10 {100*g('o2f_R@10'):.1f} | patient R@1 f2o {100*g('f2o_patient_R@1'):.1f}")
