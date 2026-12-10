"""
Phase 6/8: Domain Tokenizer & Synthetic VPL Program Generator
Uses atomic VPL tokens so an entire VPL program fits in ~20 tokens instead of 50+ character tokens,
making attention copying of dimensions (rows R cols C -> REGION x[C]; REGION y[R]) sharp and fast.

Location: poc/vpl_llm/model/tokenizer.py
"""

import json
import random
import re
from pathlib import Path


SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

VPL_KEYWORDS = [
    "PROMPT:",
    "->",
    "VPL:",
    "linear",
    "layer",
    "norm",
    "block",
    "gated",
    "mlp",
    "attention",
    "probs",
    "rows",
    "cols",
    "REGION",
    "TRANSITION",
    "c0->c1:",
    "c1->c2:",
    "HALT;",
    "MATMUL",
    "ADD_BIAS",
    "RMSNORM",
    "SWIGLU",
    "SOFTMAX",
    "W_gate",
    "W_up",
    "scores",
    "W",
    "x",
    "b",
    "y",
    "[",
    "]",
    "(",
    ")",
    ",",
    ";",
    "2",
    "4",
    "8",
    "16",
    "32",
    "64",
    "128",
    "256",
    "512",
    "1024",
    "4096",
]


class VPLDomainTokenizer:
    """
    Atomic keyword & dimension tokenizer for VPL synthesis.
    Compresses a full VPL program into ~20 tokens while preserving a 4,096-entry embedding table.
    """

    def __init__(self, target_vocab_size: int = 4096):
        self.target_vocab_size = target_vocab_size
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        base_chars = list(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            " .,;:+-*/=()[]{}<>_\n"
        )
        vocab = list(dict.fromkeys(SPECIAL_TOKENS + VPL_KEYWORDS + base_chars))

        while len(vocab) < self.target_vocab_size:
            vocab.append(f"<UNUSED_{len(vocab)}>")

        self.token_to_id = {tok: idx for idx, tok in enumerate(vocab[: self.target_vocab_size])}
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids = [self.token_to_id["<BOS>"]] if add_bos else []
        unk_id = self.token_to_id["<UNK>"]

        # Split around brackets/parens/commas/semicolons while keeping keywords intact
        spaced = re.sub(r"([\[\]\(\),;])", r" \1 ", text)
        for part in spaced.split():
            if part in self.token_to_id:
                ids.append(self.token_to_id[part])
            else:
                for ch in part:
                    ids.append(self.token_to_id.get(ch, unk_id))

        if add_eos:
            ids.append(self.token_to_id["<EOS>"])
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        tokens = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<UNK>")
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)

        raw = " ".join(tokens)
        # Re-attach punctuation cleanly: "REGION x [ 8 ] ;" -> "REGION x[8];"
        raw = re.sub(r"\s+\[", "[", raw)
        raw = re.sub(r"\[\s+", "[", raw)
        raw = re.sub(r"\s+\]", "]", raw)
        raw = re.sub(r"\s+\(", "(", raw)
        raw = re.sub(r"\(\s+", "(", raw)
        raw = re.sub(r"\s+\)", ")", raw)
        raw = re.sub(r"\s+,", ",", raw)
        raw = re.sub(r"\s+;", ";", raw)
        return raw.strip()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(
                {"target_vocab_size": self.target_vocab_size, "token_to_id": self.token_to_id},
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: Path) -> "VPLDomainTokenizer":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(target_vocab_size=data["target_vocab_size"])
        obj.token_to_id = data["token_to_id"]
        obj.id_to_token = {int(v): k for k, v in obj.token_to_id.items()}
        return obj


def generate_synthetic_vpl_dataset(num_samples: int = 512, seed: int = 42) -> list[str]:
    """Generate exhaustive + random (Natural Language Prompt -> VPL Program) training pairs."""
    rng = random.Random(seed)
    dims = ["2", "4", "8", "16", "32", "64", "128", "256"]
    ops = [
        ("linear layer", "MATMUL(W, x); ADD_BIAS(b);"),
        ("norm block", "RMSNORM(x);"),
        ("gated mlp", "SWIGLU(W_gate, W_up);"),
        ("attention probs", "SOFTMAX(scores);"),
    ]

    # Include all 4 * 8 * 8 = 256 exact combinations so every dimension pair is seen
    dataset = []
    for desc, body in ops:
        for r in dims:
            for c in dims:
                dataset.append(
                    f"PROMPT: {desc} rows {r} cols {c} -> "
                    f"VPL: REGION x[{c}]; REGION y[{r}]; "
                    f"TRANSITION c0->c1: {body} "
                    f"TRANSITION c1->c2: HALT;"
                )

    while len(dataset) < num_samples:
        r = rng.choice(dims)
        c = rng.choice(dims)
        desc, body = rng.choice(ops)
        dataset.append(
            f"PROMPT: {desc} rows {r} cols {c} -> "
            f"VPL: REGION x[{c}]; REGION y[{r}]; "
            f"TRANSITION c0->c1: {body} "
            f"TRANSITION c1->c2: HALT;"
        )
    rng.shuffle(dataset)
    return dataset
