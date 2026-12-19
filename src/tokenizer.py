"""Character-level tokenizer shared by the mini-GPT and the translator."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CharTokenizer:
    """Maps characters <-> integer ids. Id 0..3 are reserved for the
    seq2seq special tokens when `specials=True`."""

    itos: list = field(default_factory=list)
    specials: bool = False

    @classmethod
    def train(cls, text: str, specials: bool = False) -> "CharTokenizer":
        chars = sorted(set(text))
        prefix = ["<pad>", "<sos>", "<eos>"] if specials else []
        return cls(itos=prefix + chars, specials=specials)

    def __len__(self):
        return len(self.itos)

    @property
    def pad_id(self):
        return 0 if self.specials else None

    @property
    def sos_id(self):
        return 1 if self.specials else None

    @property
    def eos_id(self):
        return 2 if self.specials else None

    def encode(self, text: str, add_sos: bool = False, add_eos: bool = False,
               strict: bool = False) -> list:
        """Encode text to ids. Unknown characters raise in `strict` mode,
        otherwise they are skipped (keeps inference robust to odd inputs)."""
        ids = []
        for c in text:
            try:
                ids.append(self.itos.index(c))
            except ValueError:
                if strict:
                    raise
        if self.specials:
            if add_sos:
                ids = [self.sos_id] + ids
            if add_eos:
                ids = ids + [self.eos_id]
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if self.specials and i in (0, 1, 2):
                continue
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)
