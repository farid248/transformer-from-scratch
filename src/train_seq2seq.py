"""Train the encoder-decoder transformer on EN->AR pairs (from scratch).

Usage:
  python -m src.train_seq2seq --epochs 60
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

from .data import build_pairs
from .modules import Seq2SeqTransformer
from .tokenizer import CharTokenizer

REPO = Path(__file__).resolve().parents[1]


class PairDataset(Dataset):
    def __init__(self, pairs, src_tok, tgt_tok, max_len):
        self.pairs = pairs
        self.src_tok, self.tgt_tok = src_tok, tgt_tok
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        src, tgt = self.pairs[i]
        s = self.src_tok.encode(src.lower())
        t = self.tgt_tok.encode(tgt, add_sos=True, add_eos=True)
        return s[: self.max_len], t[: self.max_len]


def collate(batch):
    """Pad variable-length sequences; build decoder inputs/targets."""
    srcs, tgts = zip(*batch)
    max_s = max(len(s) for s in srcs)
    max_t = max(len(t) for t in tgts)
    B = len(batch)
    src = torch.zeros(B, max_s, dtype=torch.long)               # pad id = 0
    tgt_in = torch.zeros(B, max_t, dtype=torch.long)
    tgt_out = torch.zeros(B, max_t, dtype=torch.long)
    src_mask = torch.ones(B, max_s, dtype=torch.bool)          # True = pad
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src[i, : len(s)] = torch.tensor(s)
        src_mask[i, : len(s)] = False
        tgt_in[i, : len(t) - 1] = torch.tensor(t[:-1])          # <sos> ... tokens
        tgt_out[i, : len(t) - 1] = torch.tensor(t[1:])          # tokens ... <eos>
    return src, tgt_in, tgt_out, src_mask


def exact_match(model, pairs, src_tok, tgt_tok, max_len, n=None):
    """Greedy-decode and count exact string matches (after trimming <eos>)."""
    model.eval()
    pairs = pairs if n is None else pairs[:n]
    hits = 0
    with torch.no_grad():
        for src, tgt in pairs:
            s = torch.tensor([src_tok.encode(src.lower())])
            out = model.greedy_decode(s, max_len=max_len)
            pred = tgt_tok.decode(out[0].tolist())
            if pred.strip() == tgt.strip():
                hits += 1
    return hits / max(len(pairs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "weights"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train, val, test = build_pairs(seed=42)
    print(f"pairs: train={len(train)} val={len(val)} test={len(test)}")

    src_tok = CharTokenizer.train("".join(s for s, _ in train + val + test), specials=True)
    tgt_tok = CharTokenizer.train("".join(t for _, t in train + val + test), specials=True)
    print(f"vocab: src={len(src_tok)} tgt={len(tgt_tok)}")

    tr_ds = PairDataset(train, src_tok, tgt_tok, args.max_len)
    va_ds = PairDataset(val, src_tok, tgt_tok, args.max_len)
    te_ds = PairDataset(test, src_tok, tgt_tok, args.max_len)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                       collate_fn=collate)
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False,
                        collate_fn=collate)

    model = Seq2SeqTransformer(len(src_tok), len(tgt_tok), d_model=args.d_model,
                               n_heads=args.n_heads, n_layers=args.n_layers,
                               d_ff=args.d_ff, max_len=args.max_len + 2,
                               dropout=0.1)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl), pct_start=0.15
    )
    pad_ignore = torch.nn.CrossEntropyLoss(ignore_index=0)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_em": []}
    best_em = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for src, tgt_in, tgt_out, src_mask in tr_dl:
            logits = model(src, tgt_in, src_pad_mask=src_mask)
            loss = pad_ignore(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        tr_loss = tot / n

        model.eval()
        with torch.no_grad():
            tot, n = 0.0, 0
            for src, tgt_in, tgt_out, src_mask in va_dl:
                logits = model(src, tgt_in, src_pad_mask=src_mask)
                tot += pad_ignore(logits.view(-1, logits.size(-1)),
                                  tgt_out.view(-1)).item()
                n += 1
        va_loss = tot / n
        em = exact_match(model, val, src_tok, tgt_tok, args.max_len, n=120)

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_em"].append(em)
        speed = epoch / (time.time() - t0)
        print(f"epoch {epoch:3d} | train {tr_loss:.3f} | val {va_loss:.3f} "
              f"| val EM {em:5.1%} | {speed:.2f} ep/s", flush=True)

        if em > best_em:
            best_em = em
            torch.save({"model": model.state_dict(),
                        "config": {k: v for k, v in vars(args).items()},
                        "src_vocab": src_tok.itos, "tgt_vocab": tgt_tok.itos,
                        "val_em": em},
                       Path(args.out) / "seq2seq_best.pt")

    # ---- final test evaluation ----
    ckpt = torch.load(Path(args.out) / "seq2seq_best.pt", weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_em = exact_match(model, test, src_tok, tgt_tok, args.max_len)
    print(f"\nTEST exact match: {test_em:.2%} (best val EM {best_em:.2%})")

    # ---- curves ----
    Path(args.results).mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["epoch"], history["train_loss"], label="train")
    ax1.plot(history["epoch"], history["val_loss"], label="val")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy")
    ax1.set_title("EN→AR translation — loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(history["epoch"], history["val_em"], color="tab:green")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("exact match")
    ax2.set_title("Validation exact-match accuracy"); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(args.results) / "seq2seq_training_curve.png", dpi=130)
    print(f"saved curves to {args.results}/seq2seq_training_curve.png")


if __name__ == "__main__":
    main()
