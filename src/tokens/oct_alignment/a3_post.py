"""A3: post-training improvements for one A2 fold, chosen on that fold's validation fold, applied once to its test fold.

  WiSE-FT (Wortsman et al., CVPR 2022): theta(alpha) = (1 - alpha) * theta_zero-shot + alpha * theta_fine-tuned on the trainable
    tensors (the frozen ones are identical). alpha in {0.5 ... 1.0}, picked by validation mean R@1 (alpha = 1.0 is the plain fine-tune).
  QB-Norm with inverted softmax (Bogolin et al., CVPR 2022): each gallery score is normalised by how strongly the TRAINING
    queries (querybank, same modality as the query) hit that gallery item: s'(q,g) = b*s(q,g) - logsumexp_bank(b*s(bank,g)).
    Uses only training embeddings, so unlike dual-softmax it does not look at the other test queries. b picked on validation.
Reported on the test fold: plain, dual-softmax, QB-Norm - each with the same metrics/CI as eval_retrieval.py.
Writes results/a3_fold<k>.json and results/a3_test_fold<k>_emb.npz (OOF embeddings at the chosen alpha)."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octcube_common import build_model, load_index, embed, ranks, dual_softmax, V6, CKPT_DIR  # noqa: E402

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]; BETAS = [5, 10, 20, 30, 50]
R = os.path.join(V6, 'stage_a', 'results'); C = os.path.join(V6, 'stage_a', 'checkpoints')


def metrics(s_f2o, s_o2f, pid, name, n_boot=1000, seed=0):
    """Same definitions as octcube_common.retrieval_metrics, for arbitrary score matrices (rows = queries, diagonal = truth)."""
    out, rng, n = {}, np.random.default_rng(seed), s_f2o.shape[0]; pid = np.asarray(pid)
    for d, s in (('f2o', s_f2o), ('o2f', s_o2f)):
        r = ranks(s); same = pid[s.argmax(1).cpu().numpy()] == pid
        for k, v in {'R@1': r < 1, 'R@5': r < 5, 'R@10': r < 10, 'MRR': 1.0 / (r + 1), 'patient_R@1': same}.items():
            v = v.astype(float); bs = [v[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
            out[f'{name}_{d}_{k}'] = float(v.mean()); out[f'{name}_{d}_{k}_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[f'{name}_{d}_median_rank'] = float(np.median(r) + 1); out[f'{name}_{d}_mean_rank'] = float(r.mean() + 1)
    out[f'{name}_mean_R@1'] = (out[f'{name}_f2o_R@1'] + out[f'{name}_o2f_R@1']) / 2
    return out


def mean_r1(s_f2o, s_o2f):
    return float(((ranks(s_f2o) < 1).mean() + (ranks(s_o2f) < 1).mean()) / 2)


def qb(sim_q_g, sim_bank_g, beta):
    return beta * sim_q_g - torch.logsumexp(beta * sim_bank_g, dim=0, keepdim=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--ckpt', required=True); a = ap.parse_args()
    k, vk = a.fold, (a.fold + 1) % 5; df = load_index(); te, va, tr = df[df.fold == k], df[df.fold == vk], df[~df.fold.isin([k, vk])]
    model, _ = build_model(None); ft = torch.load(a.ckpt, map_location='cpu', weights_only=False)['trainable']
    params = dict(model.named_parameters()); names = [n for n in ft if n in params and n != 'logit_scale']
    base = {n: params[n].detach().cpu().clone() for n in names}

    def set_alpha(al):
        with torch.no_grad():
            for n in names: params[n].copy_(((1 - al) * base[n] + al * ft[n].float()).to(params[n].device))

    grid = {}
    for al in ALPHAS:
        set_alpha(al); vo, vi = embed(model, va.rid.tolist()); s = vi @ vo.t(); grid[al] = mean_r1(s, s.t()); print(f'fold {k} alpha {al}: val mean R@1 {100*grid[al]:.2f}', flush=True)
    best_al = max(ALPHAS, key=lambda x: (round(grid[x], 6), x)); set_alpha(best_al); print(f'fold {k}: alpha* {best_al}', flush=True)
    vo, vi = embed(model, va.rid.tolist()); to, ti = embed(model, te.rid.tolist()); bo, bi = embed(model, tr.rid.tolist())
    sv = vi @ vo.t(); bgrid = {b: mean_r1(qb(sv, bi @ vo.t(), b), qb(sv.t(), bo @ vi.t(), b)) for b in BETAS}; best_b = max(BETAS, key=lambda b: bgrid[b])
    print(f'fold {k}: QB-Norm beta grid (val) {dict((b, round(100*v, 2)) for b, v in bgrid.items())} -> beta* {best_b}', flush=True)
    st = ti @ to.t(); pid = te.patient_id.tolist(); ds = dual_softmax(st)
    out = dict(fold=k, val_fold=vk, ckpt=a.ckpt, alpha_grid_val=grid, alpha=best_al, beta_grid_val=bgrid, beta=best_b, N=len(te), chance_R1=1.0 / len(te))
    out.update(metrics(st, st.t(), pid, 'plain')); out.update(metrics(ds, ds.t(), pid, 'dsl')); out.update(metrics(qb(st, bi @ to.t(), best_b), qb(st.t(), bo @ ti.t(), best_b), pid, 'qb'))
    json.dump(out, open(f'{R}/a3_fold{k}.json', 'w'), indent=1); np.savez(f'{R}/a3_test_fold{k}_emb.npz', rids=te.rid.values, oct=to.numpy(), ir=ti.numpy(), alpha=best_al)
    print(f"fold {k} TEST (alpha {best_al}): plain f2o {100*out['plain_f2o_R@1']:.1f} o2f {100*out['plain_o2f_R@1']:.1f} | dsl f2o {100*out['dsl_f2o_R@1']:.1f} o2f {100*out['dsl_o2f_R@1']:.1f} | qb f2o {100*out['qb_f2o_R@1']:.1f} o2f {100*out['qb_o2f_R@1']:.1f}", flush=True)
    print('A3DONE', flush=True)


if __name__ == '__main__':
    main()
