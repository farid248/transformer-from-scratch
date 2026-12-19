"""Unit tests for the from-scratch transformer components.

Run:  python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import arabic_number_words, build_pairs
from src.modules import (DecoderBlock, EncoderBlock, MiniGPT,
                         MultiHeadAttention, PositionalEncoding,
                         Seq2SeqTransformer)
from src.tokenizer import CharTokenizer


# ---------- PositionalEncoding ----------

def test_positional_encoding_shape_and_determinism():
    pe = PositionalEncoding(64, max_len=128)
    x = torch.zeros(2, 10, 64)
    out = pe(x)
    assert out.shape == (2, 10, 64)
    assert torch.allclose(pe(torch.zeros(1, 5, 64)), pe(torch.zeros(1, 5, 64)))


def test_positional_encoding_first_values():
    """pe[0, i] cycles sin/cos with period 4*pi in d_model axis."""
    pe = PositionalEncoding(8, max_len=4)
    row = pe.pe[0, 0]
    assert torch.isclose(row[0], torch.tensor(0.0))       # sin(0)
    assert torch.isclose(row[1], torch.tensor(1.0))      # cos(0)
    assert torch.isclose(row[2], torch.tensor(0.0))       # sin(0/10000^(2/8))


# ---------- MultiHeadAttention ----------

def test_attention_shapes_self_and_cross():
    attn = MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 7, 32)
    out = attn(x)
    assert out.shape == (2, 7, 32)
    mem = torch.randn(2, 9, 32)
    out = attn(x, memory=mem)   # cross-attention
    assert out.shape == (2, 7, 32)


def test_causal_mask_blocks_the_future():
    """Changing future tokens must not affect past outputs."""
    torch.manual_seed(0)
    attn = MultiHeadAttention(d_model=32, n_heads=4)
    attn.eval()
    x = torch.randn(1, 6, 32)
    out1 = attn(x, causal=True)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(1, 2, 32)   # perturb positions 4,5
    out2 = attn(x2, causal=True)
    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-6), \
        "causal mask leaks information from the future"


def test_attention_rows_sum_to_one():
    attn = MultiHeadAttention(d_model=32, n_heads=4)
    attn.eval()  # disable attention dropout so rows sum to exactly 1
    x = torch.randn(1, 5, 32)
    _, a = attn(x, return_attention=True)
    assert a.shape == (1, 4, 5, 5)
    assert torch.allclose(a.sum(dim=-1), torch.ones(1, 4, 5), atol=1e-5)


# ---------- MiniGPT ----------

def test_minigpt_forward_shapes_and_loss():
    torch.manual_seed(0)
    model = MiniGPT(vocab_size=37, d_model=32, n_heads=2, n_layers=2, d_ff=64,
                    max_len=16)
    x = torch.randint(0, 37, (3, 8))
    y = torch.randint(0, 37, (3, 8))
    logits, loss = model(x, y)
    assert logits.shape == (3, 8, 37)
    assert torch.isfinite(loss)


def test_minigpt_attention_causality_end_to_end():
    torch.manual_seed(0)
    model = MiniGPT(vocab_size=11, d_model=32, n_heads=2, n_layers=2, d_ff=64,
                    max_len=16)
    model.eval()
    x = torch.randint(0, 11, (1, 6))
    l1, _ = model(x)
    x2 = x.clone()
    x2[:, 4:] = (x2[:, 4:] + 1) % 11
    l2, _ = model(x2)
    assert torch.allclose(l1[:, :4], l2[:, :4], atol=1e-5)


def test_minigpt_learns_trivial_pattern():
    """Sanity: a tiny model can memorise 'ababab...' within 60 steps."""
    torch.manual_seed(0)
    tok = CharTokenizer.train("ab")
    model = MiniGPT(len(tok), d_model=32, n_heads=2, n_layers=1, d_ff=64,
                    max_len=16, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    seq = torch.tensor([tok.encode("ab" * 8)])
    for _ in range(60):
        logits, loss = model(seq[:, :-1], seq[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2, f"failed to memorise pattern (loss {loss:.3f})"


# ---------- Seq2Seq ----------

def test_seq2seq_shapes_and_decode_produces_eos():
    torch.manual_seed(0)
    m = Seq2SeqTransformer(src_vocab=20, tgt_vocab=25, d_model=32, n_heads=2,
                           n_layers=2, d_ff=64, max_len=16)
    src = torch.randint(3, 20, (2, 5))
    tgt_in = torch.randint(3, 25, (2, 4))
    logits = m(src, tgt_in)
    assert logits.shape == (2, 4, 25)
    out = m.greedy_decode(src, max_len=8)
    assert out.shape[0] == 2
    # every emitted id must be inside the target vocabulary
    assert (out < 25).all() and (out >= 0).all()
    assert (out[:, 0] == Seq2SeqTransformer.SOS).all()


def test_padding_mask_hides_pad_tokens():
    """Pad positions should not influence the encoder output."""
    torch.manual_seed(0)
    m = Seq2SeqTransformer(src_vocab=20, tgt_vocab=25, d_model=32, n_heads=2,
                           n_layers=2, d_ff=64, max_len=16)
    m.eval()
    src = torch.randint(3, 20, (1, 5))
    pad_col = torch.full((1, 3), 0)                    # 3 pad columns
    padded = torch.cat([src, pad_col], dim=1)
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[:, 5:] = True
    out1 = m.encode(padded, src_key_padding_mask=mask)
    out2 = m.encode(src)
    assert torch.allclose(out1[:, :5], out2, atol=1e-5)


# ---------- Tokenizer & data ----------

def test_tokenizer_roundtrip():
    tok = CharTokenizer.train("hello world", specials=False)
    s = "hello world"
    assert tok.decode(tok.encode(s)) == s
    tok2 = CharTokenizer.train("أبجدهـ", specials=True)
    s2 = "أبجدهـ"
    ids = tok2.encode(s2, add_sos=True, add_eos=True)
    assert ids[0] == 1 and ids[-1] == 2
    assert tok2.decode(ids) == s2


def test_number_words():
    assert arabic_number_words(1) == "واحد"
    assert arabic_number_words(19) == "تسعة عشر"
    assert arabic_number_words(20) == "عشرون"
    assert arabic_number_words(42) == "اثنان وأربعون"
    assert arabic_number_words(100) == "مائة"
    assert arabic_number_words(142) == "مائة واثنان وأربعون"
    assert arabic_number_words(999) == "تسعمائة وتسعة وتسعون"


def test_pair_splits_are_disjoint():
    tr, va, te = build_pairs(seed=42)
    assert len(tr) > 500
    s_tr, s_va, s_te = set(tr), set(va), set(te)
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
