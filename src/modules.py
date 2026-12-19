"""Transformer building blocks implemented from scratch in PyTorch.

Every component follows "Attention Is All You Need" (Vaswani et al., 2017)
with modern touches (pre-LayerNorm, GELU). Nothing is imported from
`torch.nn.Transformer*` — the point of this repo is the internals.

Components
----------
- PositionalEncoding   sinusoidal, non-learned
- MultiHeadAttention   scaled dot-product attention with optional causal
                       mask (decoder self-attention) and optional
                       cross-attention (encoder-decoder)
- FeedForward          position-wise MLP
- Block                pre-norm transformer block (self-attention + FF)
- EncoderBlock         pre-norm block with (optional) source masking
- DecoderBlock         pre-norm block: causal self-attn + cross-attn + FF
- MiniGPT              decoder-only stack + LM head (char-level)
- Seq2SeqTransformer   full encoder-decoder translation model
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

Config = dict  # plain dict keeps the models dependency-free


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Section 3.5 of the paper).

    pe[pos, 2i]   = sin(pos / 10000^(2i/d_model))
    pe[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        return x + self.pe[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention.

    Modes
    -----
    self-attention       q = k = v = x
    causal self-attn     decoder: token i may only attend to j <= i
    cross-attention      q = x (decoder), k = v = memory (encoder output)

    Returns the attention weights so demos/tests can visualise them.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) -> (batch, heads, seq, d_head)
        b, s, _ = x.shape
        return x.view(b, s, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None,
                causal: bool = False, key_padding_mask: torch.Tensor | None = None,
                return_attention: bool = False):
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(memory if memory is not None else x))
        v = self._split_heads(self.v_proj(memory if memory is not None else x))

        # (batch, heads, seq_q, d_head) @ (batch, heads, d_head, seq_k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)

        tgt_len, src_len = scores.shape[-2], scores.shape[-1]
        if causal:
            # token i may not look at j > i
            causal_mask = torch.triu(
                torch.ones(tgt_len, src_len, dtype=torch.bool, device=x.device), 1
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
        if key_padding_mask is not None:
            # mask: (batch, src_len) True = ignore
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :].bool(), float("-inf")
            )

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ v                                   # (b, h, s_q, d_head)
        out = out.transpose(1, 2).contiguous().view(x.size(0), tgt_len, self.d_model)
        out = self.out_proj(out)
        return (out, attn) if return_attention else out


class FeedForward(nn.Module):
    """Position-wise feed-forward: Linear(d, 4d) -> GELU -> Linear(4d, d)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm decoder-style block: LN -> causal self-attn -> +res, LN -> FF -> +res."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, return_attention: bool = False):
        h = self.ln1(x)
        if return_attention:
            a, attn = self.attn(h, causal=True, return_attention=True)
            x = x + a
            x = x + self.ff(self.ln2(x))
            return x, attn
        x = x + self.attn(h, causal=True)
        x = x + self.ff(self.ln2(x))
        return x


class EncoderBlock(nn.Module):
    """Pre-norm encoder block: bidirectional self-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, src_key_padding_mask=None):
        h = self.ln1(x)
        x = x + self.attn(h, key_padding_mask=src_key_padding_mask)
        x = x + self.ff(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attn + cross-attn over memory + FF."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, memory, tgt_mask=None, memory_key_padding_mask=None):
        h = self.ln1(x)
        x = x + self.self_attn(h, causal=True)
        h = self.ln2(x)
        x = x + self.cross_attn(h, memory, key_padding_mask=memory_key_padding_mask)
        x = x + self.ff(self.ln3(x))
        return x


class MiniGPT(nn.Module):
    """Decoder-only character-level language model.

    token embedding + positional encoding -> N x Block -> LN -> LM head.
    """

    def __init__(self, vocab_size: int, d_model: int = 192, n_heads: int = 4,
                 n_layers: int = 4, d_ff: int = 768, max_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # tied embeddings (weight sharing, Section 3.4)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02) if isinstance(m, nn.Embedding) else None

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                return_attention: bool = False):
        # idx: (batch, seq) int64 token ids
        x = self.pos_enc(self.tok_emb(idx))
        attn = None
        for block in self.blocks:
            if return_attention:
                x, attn = block(x, return_attention=True)
            else:
                x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return (logits, loss, attn) if return_attention else (logits, loss)


class Seq2SeqTransformer(nn.Module):
    """Full encoder-decoder transformer for sequence transduction (translation).

    Special tokens (<pad>, <sos>, <eos>) are expected at ids 0, 1, 2.
    """

    PAD, SOS, EOS = 0, 1, 2

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 192,
                 n_heads: int = 4, n_layers: int = 3, d_ff: int = 768,
                 max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.encoder = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_enc = nn.LayerNorm(d_model)
        self.ln_dec = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, tgt_vocab)

    def encode(self, src: torch.Tensor, src_key_padding_mask=None) -> torch.Tensor:
        x = self.pos_enc(self.src_emb(src))
        for block in self.encoder:
            x = block(x, src_key_padding_mask=src_key_padding_mask)
        return self.ln_enc(x)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor,
               memory_key_padding_mask=None) -> torch.Tensor:
        x = self.pos_enc(self.tgt_emb(tgt))
        for block in self.decoder:
            x = block(x, memory, memory_key_padding_mask=memory_key_padding_mask)
        return self.ln_dec(x)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_pad_mask=None, tgt_pad_mask=None):
        memory = self.encode(src, src_key_padding_mask=src_pad_mask)
        x = self.decode(tgt, memory, memory_key_padding_mask=src_pad_mask)
        logits = self.head(x)
        return logits

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, max_len: int = 32) -> torch.Tensor:
        """Autoregressive greedy decoding (used at inference/demo time)."""
        self.eval()
        memory = self.encode(src)
        batch = src.size(0)
        ys = torch.full((batch, 1), self.SOS, dtype=torch.long, device=src.device)
        done = torch.zeros(batch, dtype=torch.bool, device=src.device)
        for _ in range(max_len - 1):
            out = self.decode(ys, memory)
            logits = self.head(out[:, -1])               # (batch, tgt_vocab)
            next_tok = logits.argmax(-1, keepdim=True)
            next_tok[done] = self.PAD
            ys = torch.cat([ys, next_tok], dim=1)
            done |= next_tok.squeeze(1) == self.EOS
            if done.all():
                break
        return ys
