# Transformers from Scratch — mini-GPT + EN→AR Seq2Seq (PyTorch)

Every component of the Transformer architecture implemented **from first
principles** in `src/modules.py` — multi-head attention with causal masking,
sinusoidal positional encoding, pre-norm blocks, encoder-decoder
cross-attention, greedy decoding. **Zero imports from `torch.nn.Transformer`**.

Two trained models in one repo:

| model | task | params | result |
|---|---|---|---|
| **MiniGPT** (decoder-only) | character-level language modelling (tiny Shakespeare) | 1.8 M | val loss ≈ 1.64 nats/char (ppl ≈ 5.2) |
| **Seq2SeqTransformer** (encoder-decoder) | English → Arabic translation (dates, weekdays, months, numbers, phrases) | 3.1 M | **exact match 89.7% val / 92.5% test** |

Both models train in **minutes on a laptop CPU** — no GPU needed. This repo
is about understanding the internals, not brute-forcing benchmarks.

## What "from scratch" means here

```
PositionalEncoding      sin/cos, non-learned (paper §3.5)
MultiHeadAttention      Q·K/√d projections, scaled dot-product, causal mask,
                        cross-attention to encoder memory, returns attention maps
FeedForward             Linear→GELU→Linear, 4× expansion
Block / EncoderBlock    pre-LayerNorm residual blocks
DecoderBlock            causal self-attn + cross-attn + FF
MiniGPT                 4 blocks, tied embeddings (paper §3.4), LM head
Seq2SeqTransformer      3+3 blocks, <pad>/<sos>/<eos>, greedy autoregressive
                        decoding, source key-padding masks
```

Training is likewise from scratch: hand-written loops with AdamW, OneCycle
LR, gradient clipping and exact-match evaluation — no `Trainer`, no
frameworks.

## Prove it works: the tests

```bash
python -m pytest tests/ -v      # 13 tests, ~5 s
```

Highlights:

- **Causality proof** — perturbing future tokens must not change past
  outputs, checked both at the attention layer and end-to-end through the
  language-model logits.
- **Attention rows sum to 1**, shapes correct for self/cross attention.
- **Padding mask proof** — appended `<pad>` columns cannot change encoder
  outputs.
- **Greedy decoding emits only valid vocab ids** (this exact test caught a
  real bug during development: argmax over the feature dimension instead of
  the LM head).
- **The model can learn** — memorises `ababab…` to < 0.2 loss in 60 steps.

## Try it

```bash
pip install -r requirements.txt
python demo/app.py           # Gradio UI with both models
```

```python
import sys; sys.path.insert(0, ".")
from src.generate import gpt_sample, translate

print(gpt_sample("weights/gpt_best.pt", "ROMEO:\n", max_tokens=200))
print(translate("weights/seq2seq_best.pt", "meeting on friday"))
# اجتماع يوم الجمعة
```

Sample translations from the trained model (greedy decoding):

| English (input) | Arabic (model output) |
|---|---|
| `23 march 1992` | ٢٣ مارس ١٩٩٢ |
| `42` | اثنان وأربعون |
| `142` | مائة واثنان وأربعون |
| `meeting on friday` | اجتماع يوم الجمعة |
| `good morning` | صباح الخير |
| `exam in september` | امتحان في سبتمبر |
| `computer vision` | الرؤية الحاسوبية |
| `999` | تسعمائة وتسعة وتسعون |

Which source characters does each generated Arabic character look at? The
[cross-attention map](results/seq2seq_attention.png) for `23 march 1992`
shows the alignment the model learned on its own (bright diagonal = each
Arabic numeral attends to its English counterpart).

## Training data

- **MiniGPT**: tiny Shakespeare (1.1 MB, public domain), char-level, 95 %
  train / 5 % held-out tail.
- **Seq2Seq**: 1,070 rule-generated bilingual pairs (`src/data.py`):
  dates (`23 march 1992 → ٢٣ مارس ١٩٩٢`), numbers 1–999 written as Arabic
  words (`142 → مائة واثنان وأربعون`), weekdays, months, and 36 everyday
  phrases + templates. Splits are disjoint **by construction**. The Arabic
  number-to-words generator is part of the repo and unit-tested.

## Train from scratch

```bash
python -m src.train_gpt --steps 3500           # ~30 min CPU
python -m src.train_seq2seq --epochs 70        # ~15 min CPU
```

Training curves are written to `results/`.

## Notes & limitations

- Character-level vocabularies keep the tokeniser trivial (and the whole
  story honest); subword tokenisation would scale better but adds machinery
  unrelated to the transformer itself.
- The translator's domain is the phrasebook above — it is a demonstration of
  attention-based transduction, not a general MT system.
- Residual errors are mostly rare compound numbers at the dataset's tail
  (the benchmark test set has 92.5% exact match; misses are single-character
  slips inside long number words).

## Author

**Farid Mohamed** — AI & Computer Vision Engineer.
Deep Learning · Object Detection · LLMs · RAG — see my other repos.
