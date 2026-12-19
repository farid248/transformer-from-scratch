"""Inference helpers: text generation (mini-GPT) and EN->AR translation."""
from __future__ import annotations

from pathlib import Path

import torch

from .modules import MiniGPT, Seq2SeqTransformer
from .tokenizer import CharTokenizer

REPO = Path(__file__).resolve().parents[1]


def _load_gpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tok = CharTokenizer(itos=ckpt["vocab"])
    model = MiniGPT(len(tok), d_model=cfg["d_model"], n_heads=cfg["n_heads"],
                    n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
                    max_len=cfg["context"] + 2, dropout=0.0)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tok


@torch.no_grad()
def gpt_sample(ckpt_path, prompt: str, max_tokens: int = 200,
               temperature: float = 0.8, top_k: int = 40) -> str:
    """Autoregressive sampling with temperature + top-k filtering."""
    model, tok = _load_gpt(ckpt_path)
    ids = tok.encode(prompt)
    context = model.max_len - 2
    ids = ids[-context:]

    for _ in range(max_tokens):
        x = torch.tensor([ids[-context:]])
        logits, _ = model(x)
        logits = logits[0, -1] / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        ids.append(nxt)
    return tok.decode(ids)


@torch.no_grad()
def gpt_next_token_probs(ckpt_path, prompt: str, top: int = 8):
    """Top next-char probabilities — used by the demo UI."""
    model, tok = _load_gpt(ckpt_path)
    ids = tok.encode(prompt)[-(model.max_len - 2):]
    logits, _ = model(torch.tensor([ids]))
    probs = torch.softmax(logits[0, -1], dim=-1)
    topk = torch.topk(probs, top)
    return [(tok.itos[i], float(p)) for p, i in zip(topk.values, topk.indices)]


def _load_seq2seq(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    src_tok = CharTokenizer(itos=ckpt["src_vocab"], specials=True)
    tgt_tok = CharTokenizer(itos=ckpt["tgt_vocab"], specials=True)
    model = Seq2SeqTransformer(len(src_tok), len(tgt_tok), d_model=cfg["d_model"],
                                n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                                d_ff=cfg["d_ff"], max_len=cfg["max_len"] + 2,
                                dropout=0.0)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, src_tok, tgt_tok


@torch.no_grad()
def translate(ckpt_path, text: str, max_len: int = 48) -> str:
    """Translate an English phrase (dates, weekdays, months, numbers, phrases)."""
    model, src_tok, tgt_tok = _load_seq2seq(ckpt_path)
    s = torch.tensor([src_tok.encode(text.lower())])
    out = model.greedy_decode(s, max_len=max_len)
    return tgt_tok.decode(out[0].tolist()).strip()


@torch.no_grad()
def translate_attention(ckpt_path, text: str, layer: int = -1, head: int = 0,
                        max_len: int = 48):
    """Translate and also return the cross-attention map of one decoder head.

    Returns (translation, attn_matrix, src_chars, tgt_chars).
    """
    model, src_tok, tgt_tok = _load_seq2seq(ckpt_path)

    s = torch.tensor([src_tok.encode(text.lower())])
    attn_maps = []

    memory = model.encode(s)
    ys = torch.full((1, 1), Seq2SeqTransformer.SOS, dtype=torch.long)
    produced = []
    n_layers = len(model.decoder)
    target_layer = layer if layer >= 0 else n_layers + layer
    for _ in range(max_len):
        x = model.pos_enc(model.tgt_emb(ys))
        for bi, block in enumerate(model.decoder):
            h = block.ln1(x)
            x = x + block.self_attn(h, causal=True)
            h = block.ln2(x)
            if bi == target_layer:
                out, attn = block.cross_attn(h, memory, return_attention=True)
                attn_maps.append(attn[0, head].detach())
                x = x + out
            else:
                x = x + block.cross_attn(h, memory)
            x = x + block.ff(block.ln3(x))
        logits = model.head(model.ln_dec(x)[:, -1])
        nxt = int(logits.argmax(-1).item())
        if nxt == Seq2SeqTransformer.EOS:
            break
        produced.append(nxt)
        ys = torch.cat([ys, torch.tensor([[nxt]])], dim=1)

    translation = tgt_tok.decode(produced).strip()
    attn = attn_maps[-1].cpu().numpy() if attn_maps else None
    src_chars = [src_tok.decode([i]) or "·" for i in s[0].tolist()]
    tgt_chars = [tgt_tok.decode([i]) or "·" for i in produced]
    return translation, attn, src_chars, tgt_chars
