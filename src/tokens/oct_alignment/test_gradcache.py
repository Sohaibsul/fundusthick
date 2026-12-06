"""Correctness checks for the GradCache step in train_align.py.
1) eval mode (deterministic): gradients from GradCache with chunk 2 == plain full-batch backprop (batch 4).
2) train mode: RandContext replays dropout / drop-path exactly (two forwards under the same context give identical outputs)."""
import sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octcube_common import build_model, CachedOLIVES
from train_align import set_trainable, loss_fn, RandContext
dev = 'cuda'; m, _ = build_model(None); set_trainable(m, 1, 1)
ds = CachedOLIVES([0, 5, 9, 13]); b = [ds[i] for i in range(4)]; O = torch.stack([x['oct'] for x in b]).to(dev); I = torch.stack([x['ir'] for x in b]).to(dev)
ps = [p for p in m.parameters() if p.requires_grad]
def ac(): return torch.autocast('cuda', dtype=torch.bfloat16)
m.eval()
m.zero_grad()
with ac(): eo = m.encode_image(O).float(); ei = m.encode_text(I).float()
loss_fn(F.normalize(eo, dim=-1), F.normalize(ei, dim=-1), 'infonce', m.logit_scale, None).backward(); g_ref = [p.grad.clone() for p in ps]
m.zero_grad(); ch = [slice(0, 2), slice(2, 4)]; ro, ri, rn = [], [], []
with torch.no_grad():
    for c in ch:
        rn.append(RandContext())
        with ac(): ro.append(m.encode_image(O[c]).float()); ri.append(m.encode_text(I[c]).float())
ro = torch.cat(ro).requires_grad_(); ri = torch.cat(ri).requires_grad_()
loss_fn(F.normalize(ro, dim=-1), F.normalize(ri, dim=-1), 'infonce', m.logit_scale, None).backward()
for c, r in zip(ch, rn):
    with r:
        with ac(): eo = m.encode_image(O[c]).float(); ei = m.encode_text(I[c]).float()
        torch.autograd.backward([eo, ei], [ro.grad[c], ri.grad[c]])
g_gc = [p.grad for p in ps]
rel = max(((a - b).norm() / (a.norm() + 1e-12)).item() for a, b in zip(g_ref, g_gc) if a.norm() > 0)
cos = F.cosine_similarity(torch.cat([g.flatten() for g in g_ref]), torch.cat([g.flatten() for g in g_gc]), dim=0).item()
print(f'[1] eval-mode GradCache vs full batch: grad cosine {cos:.6f}, max relative diff per tensor {rel:.4f}')
m.train(); r = RandContext()
with torch.no_grad():
    with r:
        with ac(): a1 = m.encode_image(O[:2]).float()
    with r:
        with ac(): a2 = m.encode_image(O[:2]).float()
    with ac(): a3 = m.encode_image(O[:2]).float()
print(f'[2] train-mode replay: same context max|diff| {(a1-a2).abs().max().item():.2e} | fresh RNG max|diff| {(a1-a3).abs().max().item():.2e}')
print('PASS' if cos > 0.999 and (a1 - a2).abs().max().item() == 0 else 'CHECK')
