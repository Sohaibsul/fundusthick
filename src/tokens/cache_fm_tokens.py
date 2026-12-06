"""Stage A Amendment 15 (2026-10-27): frozen patch tokens of two other foundation models for every OLIVES eye-visit, to test whether the
OCT-aligned OCTCube-IR encoder is needed or any strong frozen encoder gives the same gain.
  rfg   = RETFound-Green (Engelmann et al. 2024; retinal colour-fundus foundation model, ViT-S/14 + 4 registers, 384-d), local weights
  dinol = DINOv2-L/14 + 4 registers (Meta, natural images, 1024-d), timm 'vit_large_patch14_reg4_dinov2.lvd142m'
Input = the same cached IR as every Stage A model (224 x 224 uint8), resized to 392 x 392 (RETFound-Green's native size), ImageNet
normalisation; output = final-norm patch tokens (28 x 28), 2 x 2 average-pooled to the 14 x 14 grid used by ODF+, (196, D) fp16 per visit,
row order = olives_index_v2 order (same as cache/ir_tokens/zs.npy). Writes cache/ir_tokens/<name>.npy (+ .done)."""
import os, sys
import numpy as np, torch, torch.nn.functional as F, timm
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'
OUT = os.path.join(V7, 'cache', 'ir_tokens'); RFG = os.path.expanduser('~/Desktop/CUA-Net/src/pretrained/retfoundgreen_statedict.pth')
sys.path.insert(0, os.path.join(V6, 'stage_a', 'code'))


def build(name):
    from timm.layers.pos_embed import resample_abs_pos_embed
    if name == 'dinol': return timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, img_size=392, num_classes=0)
    m = timm.create_model('vit_small_patch14_reg4_dinov2', pretrained=False, img_size=392, num_classes=0); sd = torch.load(RFG, map_location='cpu')
    sd = sd.get('state_dict', sd); pe = sd['pos_embed']; g = int(round(pe.shape[1] ** 0.5))
    if g * g == pe.shape[1] and g != 28: sd['pos_embed'] = resample_abs_pos_embed(pe, new_size=(28, 28), old_size=(g, g), num_prefix_tokens=0)
    r = m.load_state_dict(sd, strict=False); print(name, 'missing', r.missing_keys, 'unexpected', r.unexpected_keys, flush=True); return m


@torch.no_grad()
def main():
    rids = np.load(os.path.join(OUT, 'rids.npy'), allow_pickle=True); dev = torch.device('cuda')
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for name in sys.argv[1:] or ['rfg', 'dinol']:
        f = os.path.join(OUT, f'{name}.npy')
        if os.path.exists(f + '.done'): continue
        m = build(name).to(dev).eval(); D = m.embed_dim; npre = m.num_prefix_tokens; mm = np.lib.format.open_memmap(f, mode='w+', dtype=np.float16, shape=(len(rids), 196, D))
        for s in range(0, len(rids), 32):
            ir = np.stack([np.load(os.path.join(V6, 'cache', 'olives_u8_v2', f'{r}.npz'))['ir'] for r in rids[s:s + 32]])
            x = torch.from_numpy(ir).to(dev).permute(0, 3, 1, 2).float() / 255; x = (F.interpolate(x, size=(392, 392), mode='bilinear', align_corners=False) - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.bfloat16): t = m.forward_features(x)[:, npre:].float()          # (B, 784, D), final norm
            t = F.avg_pool2d(t.transpose(1, 2).reshape(len(x), D, 28, 28), 2).flatten(2).transpose(1, 2)          # (B, 196, D)
            mm[s:s + len(x)] = t.cpu().numpy().astype(np.float16)
        mm.flush(); open(f + '.done', 'w').write(str(len(rids))); del mm, m; torch.cuda.empty_cache(); print('FMTOKENS', name, D, len(rids), flush=True)
    print('FMTOKENSDONE', flush=True)


if __name__ == '__main__':
    main()
