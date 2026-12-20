"""GPU training: SASRec + offline bandit warm-start. Saves checkpoints, curves and metrics."""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
import torch
from .config import get_config, DeviceManager, setup_logging, logger
from .data_generator import encode_context, ACTION_ID, CTX_DIM
from .models.sasrec import SASRec
from .models.contextual_bandit import GPUContextualBandit


def build_sequences(sessions: pd.DataFrame, L: int, min_len: int = 3):
    """-> items, acts, dts [N,L+1] left-padded full event sequences (L+1 so input/target shift gives L)."""
    I, A, D = [], [], []
    for ev in sessions.events:
        ev = json.loads(ev) if isinstance(ev, str) else ev
        if len(ev) < min_len: continue
        ev = ev[-(L + 1):]; n = len(ev)
        it = np.zeros(L + 1, np.int64); ac = np.zeros(L + 1, np.int64); dt = np.zeros(L + 1, np.float32)
        prev = None
        for j, (i, a, t) in enumerate(ev):
            p = L + 1 - n + j; it[p] = i; ac[p] = ACTION_ID[a]; dt[p] = 0 if prev is None else max(0.0, t - prev); prev = t
        I.append(it); A.append(ac); D.append(dt)
    return np.stack(I), np.stack(A), np.stack(D)


@torch.no_grad()
def eval_next_item(model, I, A, D, dev, L, k=10, bs=1024):
    """Hold out the last event: predict it from the prefix; exclude items already in the prefix."""
    model.eval(); hr = nd = 0.0; n = 0
    for s in range(0, len(I), bs):
        it = torch.as_tensor(I[s:s + bs], device=dev); ac = torch.as_tensor(A[s:s + bs], device=dev); dt = torch.as_tensor(D[s:s + bs], device=dev)
        tgt = it[:, -1]; ok = tgt != 0
        u = model.user_vector(it[:, :-1], ac[:, :-1], dt[:, :-1])
        sc = model.score_all(u)
        hist = it[:, :-1]
        mask = torch.zeros_like(sc, dtype=torch.bool); mask.scatter_(1, (hist - 1).clamp_min(0), hist != 0); mask.scatter_(1, (tgt - 1).clamp_min(0).unsqueeze(1), False)
        sc = sc.masked_fill(mask, -1e9)
        rank = (sc > sc.gather(1, (tgt - 1).clamp_min(0).unsqueeze(1))).sum(1)
        hit = (rank < k) & ok
        hr += hit.sum().item(); nd += (hit.float() / torch.log2(rank.float() + 2)).sum().item(); n += ok.sum().item()
    return hr / max(n, 1), nd / max(n, 1)


def main():
    cfg = get_config(); setup_logging("training.log"); dm = DeviceManager(cfg); dev = dm.device
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    logger.info("device=%s info=%s" % (dev, dm.info()))
    d = cfg.sub("data"); sess = pd.read_parquet(d / "sessions.parquet"); content = np.load(d / "item_embeddings.npy")
    sc = cfg.sasrec; L = sc["max_len"]
    tr = build_sequences(sess[sess.split == "train"], L); va = build_sequences(sess[sess.split == "val"], L)
    logger.info("train seqs %d, val seqs %d" % (len(tr[0]), len(va[0])))
    model = SASRec(content, sc["dim"], sc["heads"], sc["layers"], L, sc["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=sc["lr"], weight_decay=1e-4)
    Ti, Ta, Td = [torch.as_tensor(a, device=dev) for a in tr]
    n, bs, nneg, N = len(Ti), sc["batch_size"], sc["n_neg"], len(content)
    hist, best, t0 = [], -1, time.time()
    for ep in range(sc["epochs"]):
        model.train(); perm = torch.randperm(n, device=dev); tot = 0.0; steps = 0
        for s in range(0, n, bs):
            b = perm[s:s + bs]; it, ac, dt = Ti[b], Ta[b], Td[b]
            inp, pos = it[:, :-1], it[:, 1:]
            neg = torch.randint(1, N + 1, (len(b), L, nneg), device=dev)
            with dm.autocast():
                loss = model(inp, ac[:, :-1], dt[:, :-1], pos, neg)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); steps += 1
        hr, ndcg = eval_next_item(model, *va, dev, L)
        hist.append({"epoch": ep + 1, "loss": tot / steps, "val_hr10": hr, "val_ndcg10": ndcg})
        logger.info("epoch %d loss %.4f val HR@10 %.4f NDCG@10 %.4f" % (ep + 1, tot / steps, hr, ndcg))
        if ndcg > best:
            best = ndcg; torch.save(model.state_dict(), cfg.sub("models") / "sasrec.pt")
    # bandit offline warm-start from logged (context, arm, shaped reward) on the train split
    b = cfg.bandit
    bandit = GPUContextualBandit(24, CTX_DIM, b["alpha0"], b["ridge"], b["ts_scale"], dev)
    trs = sess[sess.split == "train"]
    X = np.stack([encode_context(r) for r in trs.to_dict("records")])
    bandit.update_batch(X, trs.logged_arm.values, trs.reward.values)
    bandit.save(cfg.sub("models") / "bandit_state.pt")
    out = {"train_seconds": round(time.time() - t0, 1), "best_val_ndcg10": best, "history": hist, "device": str(dev),
           "bandit_warm_start_updates": int(bandit.k)}
    (cfg.sub("metrics") / "training_summary.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(hist).to_csv(cfg.sub("metrics") / "training_history.csv", index=False)
    from .evaluate import plot_training
    plot_training(hist, cfg)
    logger.info("training done in %.1fs, best val NDCG@10 %.4f" % (time.time() - t0, best))


if __name__ == "__main__":
    main()
