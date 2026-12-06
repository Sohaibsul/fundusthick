"""Stage A v8 (2026-10-22): OCT -> IR-fundus registration from the Vessel-Anchored Matcher (VAM), for every OLIVES eye-visit.
For a visit in test fold k the VAM model of fold k is used (it never saw the patient). The OCT en-face feature map (16 x 16) is the
template; its best position / size / orientation on the IR feature map (48 x 48, stride 8 of the 384-px IR) gives the location of the
OCT cube on the fundus. Confidence = peak response minus the median response of the whole search (how clearly the match stands out).
Writes stage_a/results/vam_registration.csv: rid, fold, score, conf, size (feature cells), y, x (top-left, feature cells), flip,
plus the cube box in 768-px IR coordinates (x0, y0, side). Used to place OCT thickness / biomarker targets on the fundus."""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vam  # noqa: E402
from vam import Model, features, IDX, V7, SIZES  # noqa: E402


@torch.no_grad()
def locate_all(fi, fo):
    """fi (N, D, 48, 48), fo (N, D, 16, 16) -> per visit (score, conf, size, y, x, flip-id)."""
    out = []
    for i in range(fi.shape[0]):
        best, allv = None, []
        for s in SIZES:
            t = F.interpolate(fo[i:i + 1], size=(s, s), mode='bilinear', align_corners=False) / (s * s)
            for fl, tt in enumerate((t, t.flip(2), t.flip(3), t.flip(2).flip(3))):
                r = F.conv2d(fi[i:i + 1], tt)[0, 0]; allv.append(r.flatten()); v, ix = r.flatten().max(0)
                if best is None or v > best[0]: best = (float(v), s, int(ix) // r.shape[1], int(ix) % r.shape[1], fl)
        med = float(torch.cat(allv).median()); out.append((best[0], best[0] - med, best[1], best[2], best[3], best[4]))
    return out


def main():
    dev = torch.device('cuda'); df = pd.read_csv(IDX); rows = []
    for k in range(5):
        ck = torch.load(os.path.join(V7, 'stage_a', 'checkpoints', f'vam_fold{k}', 'best.pt'), map_location='cpu', weights_only=False)
        m = Model('vam', ck['args'].get('dim', 64)).to(dev); m.load_state_dict(ck['model']); m.eval()
        te = df[df.fold == k]; fi, fo = features(m, te.rid.tolist(), 'vam', dev)
        for rid, (sc, cf, s, y, x, fl) in zip(te.rid, locate_all(fi, fo)):
            rows.append(dict(rid=rid, fold=k, score=sc, conf=cf, size=s, y=y, x=x, flip=fl, x0=x * 16, y0=y * 16, side=s * 16))
        print('fold', k, len(te), flush=True)
    d = pd.DataFrame(rows).sort_values('rid'); d.to_csv(os.path.join(V7, 'stage_a', 'results', 'vam_registration.csv'), index=False)
    cx, cy = d.x0 + d.side / 2, d.y0 + d.side / 2
    print('cube centre on 768-px IR: x %.0f +- %.0f, y %.0f +- %.0f | side %.0f +- %.0f px | flips %s' % (cx.mean(), cx.std(), cy.mean(), cy.std(), d.side.mean(), d.side.std(), d.flip.value_counts().to_dict()))
    print('REGDONE', len(d))


if __name__ == '__main__':
    main()
