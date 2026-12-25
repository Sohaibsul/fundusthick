"""Stage A v8 (2026-10-22): patch tokens of the OCTCube-IR fundus encoder for every OLIVES eye-visit, so that dense OCT-distillation
heads can be trained on top of the frozen encoder cheaply.
Encoders: 'zs' = published OCTCube-IR (zero-shot, Nature BME 2026); 'f0'..'f4' = our Stage A v2 model whose TEST fold is k
(fold 0 = checkpoints_v2/a1_v2_siglip_b64_hn, folds 1-4 = checkpoints_v2/a2_fold<k>): the f<k> tokens of fold-k visits come from a
model that never saw those patients. Input = the cached IR (224 x 224, ImageNet normalisation, as in Stage A training); output =
last-block tokens without the CLS token, (196, 1024) fp16 per visit, row order = olives_index_v2 order.
Env LAYERS (e.g. '12,18', 1-indexed blocks) caches intermediate blocks instead, as <enc>_b<L>.npy (Amendment 9).
Run with the OCTCube environment (v4/venv_octcube). Writes cache/ir_tokens/<enc>.npy (memmap) + rids.npy, resumable per encoder."""
import os, sys
import numpy as np, torch
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'
os.environ.setdefault('OLIVES_INDEX', os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')); os.environ.setdefault('OLIVES_CACHE', os.path.join(V6, 'cache', 'olives_u8_v2'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import octcube_common as oc  # noqa: E402
OUT = os.path.join(V7, 'cache', 'ir_tokens'); C2 = os.path.join(V6, 'stage_a', 'checkpoints_v2')
ENC = {'zs': None, 'f0': os.path.join(C2, 'a1_v2_siglip_b64_hn', 'best.pt'), **{f'f{k}': os.path.join(C2, f'a2_fold{k}', 'best.pt') for k in range(1, 5)}}


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True); idx = oc.load_index(); rids = idx.rid.values; np.save(os.path.join(OUT, 'rids.npy'), rids)
    ds = oc.CachedOLIVES(rids, augment=False); dev = torch.device('cuda')
    for name, ck in ENC.items():
        LY = [int(x) for x in os.environ['LAYERS'].split(',')] if os.environ.get('LAYERS') else [None]
        fs = {L: os.path.join(OUT, f'{name}.npy' if L is None else f'{name}_b{L}.npy') for L in LY}
        if all(os.path.exists(f + '.done') for f in fs.values()): continue
        model, _ = oc.build_model(ck, device=dev); model.eval(); tower = model.text; tr = getattr(tower, 'trunk', tower); grab = {}
        blocks = tr.blocks if hasattr(tr, 'blocks') else [m for m in tr.modules() if hasattr(m, 'blocks')][0].blocks
        hs = [blocks[-1 if L is None else L - 1].register_forward_hook(lambda m, i, o, L=L: grab.__setitem__(L, o[0] if isinstance(o, tuple) else o)) for L in LY]
        mm = {L: np.lib.format.open_memmap(f, mode='w+', dtype=np.float16, shape=(len(rids), 196, 1024)) for L, f in fs.items()}
        dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=4); n = 0
        for b in dl:
            with torch.autocast('cuda', dtype=torch.float16):
                model.encode_text(b['ir'].to(dev))
            for L in LY: t = grab[L][:, -196:].float().cpu().numpy().astype(np.float16); mm[L][n:n + len(t)] = t
            n += len(t)
        for L, f in fs.items(): mm[L].flush(); open(f + '.done', 'w').write(str(n))
        del mm; [h.remove() for h in hs]; del model; torch.cuda.empty_cache(); print('TOKENS', name, LY, n, flush=True)
    print('TOKENSDONE', flush=True)


if __name__ == '__main__':
    main()
