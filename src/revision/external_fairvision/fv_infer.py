"""REV P1-EXT: run the OLIVES-trained thickness networks on FairVision SLO crops (no training). Each network = mean mu map of its five fold
models. usage: fv_infer.py <split> <variant> <set: v1|v3> <which: ft15|all>  -> results/fairvision/pred/<set>_<split>_<variant>/<tag>.npy"""
import os, sys, numpy as np, torch
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'
src = open(f'{V7}/stage_a/code/train_odf_rev.py').read(); g = {'__name__': 'fv'}; exec(src[:src.index('def main(')], g)
split, var, mset, which = sys.argv[1:5]; TK = f'{N}/results/fairvision/tokens/{split}_{var}'; O = f'{N}/results/fairvision/pred/{mset}_{split}_{var}'; os.makedirs(O, exist_ok=True)
CK = f'{V7}/stage_a/checkpoints/odf' if mset == 'v1' else f'{N}/stage_a_v3/checkpoints/odf'
E = ['f', 'zs', 'rfg', 'dinol']
if mset == 'v1':
    ebr = ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]; tok = [{'f': 'odf_ebrtok'}.get(e, f'odf_ebrtok_{e}') + ('' if s == 0 else f'_s{s}') for e in E for s in range(3)]
    lf = [f'rev_tok_{e}_nobm_s{s}' for e in E for s in range(3)]; extra = ['odf_ebrtok_multi', 'odf_deeprt']
else:
    ebr = ['v3_ebr', 'v3_ebr_s1', 'v3_ebr_s2'] + [f'v3_ebr_s{s}' for s in range(3, 15)]; tok = [f'v3_ebrtok_{e}' + ('' if s == 0 else f'_s{s}') for e in E for s in range(3)]
    lf = [f'v3_lf_{e}_s{s}' for e in E for s in range(3)]; extra = ['v3_multi', 'v3_deeprt']
TAGS = ebr[:3] + tok if which == 'ft15' else ebr + tok + lf + extra
ids = np.load(f'{TK}/ids.npy'); IR = np.load(f'{TK}/ir224.npy'); dev = torch.device('cuda')
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
TOK = {}
def tokens(name):
    if name not in TOK: TOK[name] = np.load(f'{TK}/{name}.npy', mmap_mode='r')
    return TOK[name]
K = len(g['BM_USE'])
for tag in TAGS:
    out = f'{O}/{tag}.npy'
    if os.path.exists(out): continue
    acc = np.zeros((len(ids), 56, 56), np.float32)
    for k in range(5):
        ck = torch.load(f'{CK}/{tag}_fold{k}.pt', map_location='cpu', weights_only=False); a = ck['args']; arch, enc = a['arch'], a.get('enc', 'f')
        if arch == 'ebrtok':
            src_t = [f'f{k}', 'rfg', 'dinol'] if enc == 'multi' else [f'f{k}' if enc == 'f' else enc]; din = sum(tokens(t).shape[-1] for t in src_t)
            m = g['EbrTokODF'](K, din)
        else: m = {'ebrahimi': g['EbrahimiUNet'], 'deeprt': g['DeepRT']}[arch](K); src_t = []
        m.load_state_dict(ck['model']); m.to(dev).eval()
        for s in range(0, len(ids), 32):
            x = ((torch.from_numpy(IR[s:s + 32]).to(dev).permute(0, 3, 1, 2).float() / 255) - MEAN) / STD
            t = None
            if src_t:
                t = torch.from_numpy(np.concatenate([np.asarray(tokens(n)[s:s + 32]) for n in src_t], 2)).to(dev)
                t = t.float().transpose(1, 2).reshape(len(x), -1, 14, 14)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): mu, _, _ = m(t, x)
            acc[s:s + len(x)] += (mu.float() * g['TS'] + g['TM']).cpu().numpy()
        del m; torch.cuda.empty_cache()
    np.save(out, (acc / 5).astype(np.float16)); print(tag, 'done', flush=True)
np.save(f'{O}/ids.npy', ids); print('FVINFERDONE', mset, split, var, which, flush=True)
