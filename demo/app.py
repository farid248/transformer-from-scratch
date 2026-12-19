"""Gradio demo for the from-scratch transformer: mini-GPT + EN->AR translator.

Run:  python demo/app.py   (needs trained weights in weights/)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.generate import (gpt_next_token_probs, gpt_sample,  # noqa: E402
                          translate, translate_attention)

GPT_CKPT = REPO / "weights" / "gpt_best.pt"
S2S_CKPT = REPO / "weights" / "seq2seq_best.pt"

import gradio as gr  # noqa: E402

try:  # register an Arabic-capable font for matplotlib labels
    from arabic_reshaper import reshape
    from bidi.algorithm import get_display

    def ar(s: str) -> str:
        return get_display(reshape(s))

    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(REPO / "fonts" / "Amiri-Regular.ttf"))
    plt.rcParams["font.family"] = ["Amiri", "DejaVu Sans"]
except Exception:  # pragma: no cover
    def ar(s: str) -> str:
        return s


def generate_text(prompt, temperature, top_k, max_tokens):
    if not GPT_CKPT.exists():
        return "**Weights not found** — run `python -m src.train_gpt` first."
    if not prompt:
        prompt = "ROMEO:\n"
    text = gpt_sample(GPT_CKPT, prompt, max_tokens=int(max_tokens),
                      temperature=float(temperature), top_k=int(top_k))
    return f"```\n{text}\n```"


def show_top_chars(prompt):
    if not GPT_CKPT.exists() or not prompt:
        return None
    probs = gpt_next_token_probs(GPT_CKPT, prompt, top=10)
    chars = [repr(c) for c, _ in probs]
    vals = [p for _, p in probs]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(chars[::-1], vals[::-1], color="#4C72B0")
    ax.set_xlabel("probability")
    ax.set_title(f"next-char distribution after ...{prompt[-12:]!r}")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    out = "/tmp/gpt_topk.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def translate_text(text, show_attention):
    if not S2S_CKPT.exists():
        return "**Weights not found** — run `python -m src.train_seq2seq` first.", None
    if not text.strip():
        text = "23 march 1992"
    if show_attention:
        translation, attn, src_chars, tgt_chars = translate_attention(
            S2S_CKPT, text, layer=-1, head=0)
        img = _attention_heatmap(attn, src_chars, tgt_chars) if attn is not None else None
        return translation, img
    return translate(S2S_CKPT, text), None


def _attention_heatmap(attn, src_chars, tgt_chars):
    fig, ax = plt.subplots(figsize=(max(4, 0.35 * len(src_chars)) + 1,
                                    max(3, 0.35 * len(tgt_chars)) + 1))
    ax.imshow(attn, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_chars)), [ar(c) for c in src_chars], fontsize=9)
    ax.set_yticks(range(len(tgt_chars)), [ar(c) for c in tgt_chars], fontsize=9)
    ax.set_xlabel("source (English)")
    ax.set_ylabel("generated (Arabic)")
    ax.set_title("cross-attention (last decoder layer, head 0)")
    fig.tight_layout()
    out = "/tmp/s2s_attention.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


with gr.Blocks(title="Transformers from scratch — GPT + Seq2Seq") as demo:
    gr.Markdown(
        "# Transformers from Scratch (PyTorch)\n"
        "Two models built **entirely from first principles** "
        "(`src/modules.py` — no `torch.nn.Transformer`): a decoder-only "
        "mini-GPT for character-level text generation, and a full "
        "encoder-decoder for English → Arabic translation."
    )
    with gr.Tab("Mini-GPT — text generation"):
        with gr.Row():
            with gr.Column():
                gpt_prompt = gr.Textbox(
                    value="ROMEO:\n", label="Prompt",
                    info="char-level model — any characters from the corpus work")
                gpt_temp = gr.Slider(0.1, 1.5, value=0.8, label="Temperature")
                gpt_topk = gr.Slider(1, 80, value=40, step=1, label="Top-k")
                gpt_len = gr.Slider(50, 500, value=250, step=10, label="Max tokens")
                gpt_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                gpt_out = gr.Markdown(label="Generated text")
                gpt_dist = gr.Image(label="Next-char distribution")
        gpt_btn.click(generate_text,
                     [gpt_prompt, gpt_temp, gpt_topk, gpt_len], gpt_out)
        gpt_prompt.change(show_top_chars, gpt_prompt, gpt_dist)

    with gr.Tab("EN → AR translator"):
        with gr.Row():
            with gr.Column():
                s2s_in = gr.Textbox(
                    value="23 march 1992", label="English input",
                    info="dates, weekdays, months, numbers (1-999), common phrases")
                s2s_attn = gr.Checkbox(value=True, label="Show cross-attention map")
                s2s_btn = gr.Button("Translate", variant="primary")
            with gr.Column():
                s2s_out = gr.Textbox(label="Arabic output")
                s2s_img = gr.Image(label="Attention")

        def _t(text, show_attn):
            tr, img = translate_text(text, show_attn)
            return tr, img

        s2s_btn.click(_t, [s2s_in, s2s_attn], [s2s_out, s2s_img])
        gr.Examples(
            examples=[["23 march 1992"], ["42"], ["meeting on friday"],
                      ["good morning"], ["exam in september"], ["999"],
                      ["i was born in july"], ["computer vision"]],
            inputs=s2s_in, label="Try these")


if __name__ == "__main__":
    demo.launch()
