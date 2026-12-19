"""Train the char-level mini-GPT language model from scratch (CPU-friendly).

Usage:
  python -m src.train_gpt --steps 1500 --batch 16 --context 128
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

from .data import load_lm_corpus
from .modules import MiniGPT
from .tokenizer import CharTokenizer

REPO = Path(__file__).resolve().parents[1]


def get_batch(ids: torch.Tensor, batch: int, context: int, gen=None):
    """Random (x, y) windows: y is x shifted by one token (next-char task)."""
    ix = torch.randint(len(ids) - context - 1, (batch,), generator=gen)
    x = torch.stack([ids[i: i + context] for i in ix])
    y = torch.stack([ids[i + 1: i + context + 1] for i in ix])
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "data_tinyshakespeare.txt"))
    ap.add_argument("--out", default=str(REPO / "weights"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cpu"

    text = load_lm_corpus(args.data)
    tok = CharTokenizer.train(text)
    print(f"corpus: {len(text):,} chars | vocab: {len(tok)}")

    ids = torch.tensor(tok.encode(text), dtype=torch.long)

    # 5% held-out tail for validation
    split = int(len(ids) * 0.95)
    train_ids, val_ids = ids[:split], ids[split:]
    gen = torch.Generator().manual_seed(args.seed)

    model = MiniGPT(len(tok), d_model=args.d_model, n_heads=args.n_heads,
                    n_layers=args.n_layers, d_ff=args.d_ff, max_len=args.context + 2,
                    dropout=0.1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1
    )

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "gpt_tokenizer.txt").write_text(
        "\n".join(tok.itos), encoding="utf-8")

    history = {"step": [], "train_loss": [], "val_loss": []}
    best_val = math.inf
    t0 = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        x, y = get_batch(train_ids, args.batch, args.context, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_ids, max(args.batch // 2, 4), args.context, gen)
                _, vloss = model(vx, vy)
            tl, vl = loss.item(), vloss.item()
            history["step"].append(step)
            history["train_loss"].append(tl)
            history["val_loss"].append(vl)
            ppl = math.exp(vl)
            speed = step / (time.time() - t0)
            print(f"step {step:5d} | train {tl:.3f} | val {vl:.3f} "
                  f"| val ppl {ppl:7.2f} | {speed:.1f} steps/s")
            if vl < best_val:
                best_val = vl
                torch.save({"model": model.state_dict(),
                            "config": {k: v for k, v in vars(args).items()},
                            "vocab": tok.itos, "val_loss": vl},
                           Path(args.out) / "gpt_best.pt")

    # ---- training curve ----
    Path(args.results).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(history["step"], history["train_loss"], label="train loss")
    ax.plot(history["step"], history["val_loss"], label="val loss")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy (nats/char)")
    ax.set_title("MiniGPT — tiny Shakespeare (char-level, from scratch)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(args.results) / "gpt_training_curve.png", dpi=130)

    # ---- sample generation for the README ----
    from .generate import gpt_sample
    sample = gpt_sample(Path(args.out) / "gpt_best.pt", "ROMEO:\n", max_tokens=200,
                        temperature=0.8, top_k=40)
    (Path(args.results) / "gpt_sample.txt").write_text(sample, encoding="utf-8")
    print("\n---- sample ----\n" + sample[:400])


if __name__ == "__main__":
    main()
