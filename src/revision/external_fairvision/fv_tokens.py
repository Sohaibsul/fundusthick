"""REV P1-EXT: frozen foundation-model tokens for FairVision SLO crops, exactly as for OLIVES (cache_ir_tokens.py / cache_fm_tokens.py):
OCTCube-IR zs and f0-f4 (last block, 196 x 1024), RETFound-Green and DINOv2-L (392 px, final norm, 2x2 pooled to 196 tokens).
usage: fv_tokens.py <split> <variant: none|msd>   -> results/fairvision/tokens/<split>_<variant>/<enc>.npy + ids.npy"""
import os, sys, numpy as np, torch, torch.nn.functional as F, cv2
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; T = f'{N}/code/review/tokens'; sys.path.insert(0, T)
import octcube_common as oc  # noqa: E402
fm = {}; exec(open(f'{T}/cache_fm_tokens.py').read().split('@torch.no_grad()')[0], fm)
split, var = sys.argv[1], sys.argv[2]; O = f'{N}/results/fairvision/tokens/{split}_{var}'; os.makedirs(O, exist_ok=True)
C = f'{N}/results/fairvision/crops/{split}'; ids = sorted(f[:-4] for f in os.listdir(C) if f.endswith('.png')); np.save(f'{O}/ids.npy', np.array(ids))
OL_MEAN, OL_SD = 127.69, 29.51                                     # OLIVES IR: global mean, mean per-image SD (300 random visits)
def load(i):
    a = cv2.imread(f'{C}/{i}.png', 0).astype(np.float32)
    if var == 'msd': a = (a - a.mean()) / (a.std() + 1e-6) * OL_SD + OL_MEAN
    return np.repeat(np.clip(a, 0, 255)[..., None], 3, 2).astype(np.uint8)
IR = np.stack([load(i) for i in ids]); np.save(f'{O}/ir224.npy', IR)  # uint8, the exact network input before normalisation
dev = torch.device('cuda'); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
x_all = torch.from_numpy(IR).permute(0, 3, 1, 2).float() / 255
with torch.no_grad():
    C2 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_a/checkpoints_v2'
    ENC = {'zs': None, 'f0': f'{C2}/a1_v2_siglip_b64_hn/best.pt', **{f'f{k}': f'{C2}/a2_fold{k}/best.pt' for k in range(1, 5)}}   # as cache_ir_tokens.py
    for name, ck in ENC.items():
        if os.path.exists(f'{O}/{name}.npy.done'): continue
        model, _ = oc.build_model(ck, device=dev); model.eval(); tr = getattr(model.text, 'trunk', model.text); grab = {}
        blocks = tr.blocks if hasattr(tr, 'blocks') else [m for m in tr.modules() if hasattr(m, 'blocks')][0].blocks
        h = blocks[-1].register_forward_hook(lambda m, i, o: grab.__setitem__('t', o[0] if isinstance(o, tuple) else o))
        mm = np.lib.format.open_memmap(f'{O}/{name}.npy', mode='w+', dtype=np.float16, shape=(len(ids), 196, 1024))
        for s in range(0, len(ids), 16):
            x = ((x_all[s:s + 16].to(dev)) - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.float16): model.encode_text(x)
            mm[s:s + len(x)] = grab['t'][:, -196:].float().cpu().numpy().astype(np.float16)
        mm.flush(); open(f'{O}/{name}.npy.done', 'w').write(str(len(ids))); h.remove(); del model, mm; torch.cuda.empty_cache(); print('TOK', name, flush=True)
    for name in ('rfg', 'dinol'):
        if os.path.exists(f'{O}/{name}.npy.done'): continue
        m = fm['build'](name).to(dev).eval(); D = m.embed_dim; npre = m.num_prefix_tokens; mm = np.lib.format.open_memmap(f'{O}/{name}.npy', mode='w+', dtype=np.float16, shape=(len(ids), 196, D))
        for s in range(0, len(ids), 16):
            x = (F.interpolate(x_all[s:s + 16].to(dev), size=(392, 392), mode='bilinear', align_corners=False) - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.bfloat16): t = m.forward_features(x)[:, npre:].float()
            mm[s:s + len(x)] = F.avg_pool2d(t.transpose(1, 2).reshape(len(x), D, 28, 28), 2).flatten(2).transpose(1, 2).cpu().numpy().astype(np.float16)
        mm.flush(); open(f'{O}/{name}.npy.done', 'w').write(str(len(ids))); del m, mm; torch.cuda.empty_cache(); print('TOK', name, flush=True)
print('FVTOKENSDONE', split, var, flush=True)
