"""
Phase 6: Full Micro-LLM Forward Pass & Autoregressive Token Generator in VPL-VEM
Combines:
  - Sparse CSR VPL Matrix-Vector state evolution (V_{t+1} = M_full * V_t + c_full)
  - Phase 5 VPL Nonlinear & Normalization operators (RMSNorm, SwiGLU, Causal & Vocab Softmax)
  - Multi-Head Causal Self-Attention with Rotary/Sinusoidal Positional Embeddings
  - Autoregressive generation loop with step-by-step VEM state inspection

Location: poc/vpl_llm/translator/vpl_transformer.py
"""

import json
import time
from pathlib import Path
import numpy as np

from poc.vpl_llm.operations.matrix_vector.micro_llm_matrix_vector import (
    build_vpl_matrix_vector_program,
    execute_sparse_vem,
)
from poc.vpl_llm.operations.nonlinear.vpl_nonlinear_ops import (
    vpl_rmsnorm,
    vpl_softmax,
    vpl_swiglu,
)


def _sinusoidal_positions(seq_len: int, d_model: int) -> np.ndarray:
    """Deterministic sinusoidal positional embeddings of shape (seq_len, d_model)."""
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float64) * (-np.log(10000.0) / d_model))
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


class VPLMicroTransformer:
    """
    Executes a decoder-only transformer by lowering every linear projection into a
    compiled VPL sparse matrix program (M_full, c_full) and executing it via VEM.
    """

    def __init__(self, spec: dict, weights: dict, compile_vpl: bool = True):
        self.spec = spec
        self.weights = weights
        self.compile_vpl = compile_vpl
        self.pos_table = _sinusoidal_positions(spec["context_length"], spec["d_model"])
        self.vpl_programs = {}
        self.vem_steps_total = 0

        if compile_vpl:
            self._compile_all_linear_layers()

    @classmethod
    def from_random_weights(cls, spec: dict, seed: int = 42, compile_vpl: bool = True) -> "VPLMicroTransformer":
        """Initialize deterministic small weights matching spec_micro_llm.json."""
        rng = np.random.default_rng(seed=seed)
        V = spec["vocab_size"]
        D = spec["d_model"]
        F = spec["d_ff"]
        L = spec["n_layers"]

        weights = {
            "tok_emb": rng.normal(0.0, 0.02, size=(V, D)),
            "layers": [],
            "norm_final": np.ones((D,), dtype=np.float64),
            "lm_head_W": rng.normal(0.0, 0.02, size=(V, D)),
            "lm_head_b": np.zeros((V,), dtype=np.float64),
        }

        for _ in range(L):
            weights["layers"].append({
                "norm_attn": np.ones((D,), dtype=np.float64),
                "Wq": rng.normal(0.0, 0.02, size=(D, D)),
                "bq": np.zeros((D,), dtype=np.float64),
                "Wk": rng.normal(0.0, 0.02, size=(D, D)),
                "bk": np.zeros((D,), dtype=np.float64),
                "Wv": rng.normal(0.0, 0.02, size=(D, D)),
                "bv": np.zeros((D,), dtype=np.float64),
                "Wo": rng.normal(0.0, 0.02, size=(D, D)),
                "bo": np.zeros((D,), dtype=np.float64),
                "norm_ffn": np.ones((D,), dtype=np.float64),
                "W_gate": rng.normal(0.0, 0.02, size=(F, D)),
                "b_gate": np.zeros((F,), dtype=np.float64),
                "W_up": rng.normal(0.0, 0.02, size=(F, D)),
                "b_up": np.zeros((F,), dtype=np.float64),
                "W_down": rng.normal(0.0, 0.02, size=(D, F)),
                "b_down": np.zeros((D,), dtype=np.float64),
            })

        return cls(spec=spec, weights=weights, compile_vpl=compile_vpl)

    def _compile_all_linear_layers(self) -> None:
        """Pre-compile every linear projection into a VPL algebraic tuple (M_full, c_full)."""
        D = self.spec["d_model"]
        F = self.spec["d_ff"]
        dummy_d = np.zeros((D,), dtype=np.float64)
        dummy_f = np.zeros((F,), dtype=np.float64)

        for idx, layer in enumerate(self.weights["layers"]):
            for name in ("q", "k", "v", "o"):
                key = f"layer{idx}_W{name}"
                self.vpl_programs[key] = build_vpl_matrix_vector_program(
                    layer[f"W{name}"], dummy_d, layer[f"b{name}"], program_name=key
                )
            for name, dummy_in in (("gate", dummy_d), ("up", dummy_d), ("down", dummy_f)):
                key = f"layer{idx}_W_{name}"
                self.vpl_programs[key] = build_vpl_matrix_vector_program(
                    layer[f"W_{name}"], dummy_in, layer[f"b_{name}"], program_name=key
                )

        self.vpl_programs["lm_head"] = build_vpl_matrix_vector_program(
            self.weights["lm_head_W"], dummy_d, self.weights["lm_head_b"], program_name="lm_head"
        )

    def _run_vpl_linear_sequence(self, prog_key: str, X_seq: np.ndarray) -> np.ndarray:
        """
        Execute a linear projection over a token sequence X_seq of shape (seq_len, in_dim)
        by updating the input slice of V0 and running VEM state evolution for each token.
        """
        prog = self.vpl_programs[prog_key]
        cols = prog["dimensions"]["cols"]
        n_ctrl = prog["dimensions"]["n_ctrl"]
        seq_len = X_seq.shape[0]
        outputs = []

        for t in range(seq_len):
            prog["V0"][n_ctrl : n_ctrl + cols] = X_seq[t]
            res = execute_sparse_vem(prog)
            self.vem_steps_total += res["steps_executed"]
            outputs.append(res["y_out"])

        return np.vstack(outputs)

    def forward_vpl(self, token_ids: list[int]) -> dict:
        """Run full decoder-only forward pass through VEM and return logits + layer trace."""
        T = len(token_ids)
        assert 1 <= T <= self.spec["context_length"], f"Sequence length {T} exceeds context_length"

        D = self.spec["d_model"]
        H = self.spec["n_heads"]
        d_head = self.spec["d_head"]
        eps = self.spec["norm_eps"]
        self.vem_steps_total = 0

        # 1. Token + Positional Embeddings: (T, D)
        x = self.weights["tok_emb"][token_ids] + self.pos_table[:T]
        layer_diagnostics = []

        # 2. Transformer Blocks
        for idx, layer in enumerate(self.weights["layers"]):
            # Pre-Attention RMSNorm
            h_norm = vpl_rmsnorm(x, layer["norm_attn"], eps=eps)["output"]

            # Q, K, V Projections via VPL-VEM
            Q = self._run_vpl_linear_sequence(f"layer{idx}_Wq", h_norm)
            K = self._run_vpl_linear_sequence(f"layer{idx}_Wk", h_norm)
            V = self._run_vpl_linear_sequence(f"layer{idx}_Wv", h_norm)

            # Reshape to Multi-Head: (H, T, d_head)
            Qh = Q.reshape(T, H, d_head).transpose(1, 0, 2)
            Kh = K.reshape(T, H, d_head).transpose(1, 0, 2)
            Vh = V.reshape(T, H, d_head).transpose(1, 0, 2)

            # Scaled Causal Dot-Product Attention per head
            head_outputs = []
            for h in range(H):
                scores = (Qh[h] @ Kh[h].T) / np.sqrt(float(d_head))
                attn_probs = vpl_softmax(scores, causal_mask=True)["output"]
                head_outputs.append(attn_probs @ Vh[h])

            # Concatenate heads -> (T, D) and run Output Projection via VPL-VEM
            concat_heads = np.concatenate(head_outputs, axis=-1)
            attn_out = self._run_vpl_linear_sequence(f"layer{idx}_Wo", concat_heads)
            x = x + attn_out  # Residual connection

            # Pre-FFN RMSNorm + SwiGLU MLP via VPL-VEM
            f_norm = vpl_rmsnorm(x, layer["norm_ffn"], eps=eps)["output"]
            gate = self._run_vpl_linear_sequence(f"layer{idx}_W_gate", f_norm)
            up = self._run_vpl_linear_sequence(f"layer{idx}_W_up", f_norm)
            swiglu_act = vpl_swiglu(gate, up)["output"]
            ffn_out = self._run_vpl_linear_sequence(f"layer{idx}_W_down", swiglu_act)
            x = x + ffn_out  # Residual connection

            layer_diagnostics.append({
                "layer": idx,
                "residual_norm": round(float(np.linalg.norm(x)), 6),
            })

        # 3. Final RMSNorm & LM-Head Vocabulary Projection on last token
        x_final = vpl_rmsnorm(x, self.weights["norm_final"], eps=eps)["output"]
        last_hidden = x_final[-1:]  # (1, D)
        logits = self._run_vpl_linear_sequence("lm_head", last_hidden)[0]  # (vocab_size,)
        probs = vpl_softmax(logits, causal_mask=False)["output"]

        return {
            "logits": logits,
            "probs": probs,
            "vem_steps_total": self.vem_steps_total,
            "layer_diagnostics": layer_diagnostics,
        }

    def forward_reference_numpy(self, token_ids: list[int]) -> np.ndarray:
        """Pure NumPy reference forward pass for numerical parity verification."""
        T = len(token_ids)
        D = self.spec["d_model"]
        H = self.spec["n_heads"]
        d_head = self.spec["d_head"]
        eps = self.spec["norm_eps"]

        def rms(z, g):
            return z / np.sqrt(np.mean(z**2, axis=-1, keepdims=True) + eps) * g

        x = self.weights["tok_emb"][token_ids] + self.pos_table[:T]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)

        for layer in self.weights["layers"]:
            hn = rms(x, layer["norm_attn"])
            Q = hn @ layer["Wq"].T + layer["bq"]
            K = hn @ layer["Wk"].T + layer["bk"]
            V = hn @ layer["Wv"].T + layer["bv"]

            Qh = Q.reshape(T, H, d_head).transpose(1, 0, 2)
            Kh = K.reshape(T, H, d_head).transpose(1, 0, 2)
            Vh = V.reshape(T, H, d_head).transpose(1, 0, 2)

            heads = []
            for h in range(H):
                sc = (Qh[h] @ Kh[h].T) / np.sqrt(float(d_head))
                sc[mask] = -np.inf
                ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
                pr = ex / np.sum(ex, axis=-1, keepdims=True)
                heads.append(pr @ Vh[h])

            x = x + (np.concatenate(heads, axis=-1) @ layer["Wo"].T + layer["bo"])
            fn = rms(x, layer["norm_ffn"])
            g = fn @ layer["W_gate"].T + layer["b_gate"]
            u = fn @ layer["W_up"].T + layer["b_up"]
            silu = g / (1.0 + np.exp(-g))
            x = x + ((silu * u) @ layer["W_down"].T + layer["b_down"])

        xf = rms(x, self.weights["norm_final"])
        return xf[-1] @ self.weights["lm_head_W"].T + self.weights["lm_head_b"]

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict:
        """Autoregressively generate tokens through VPL-VEM."""
        rng = np.random.default_rng(seed=seed)
        tokens = list(prompt_ids)
        step_logs = []

        t0 = time.perf_counter()
        for step in range(max_new_tokens):
            window = tokens[-self.spec["context_length"] :]
            out = self.forward_vpl(window)
            logits = out["logits"]

            if temperature <= 0.0:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                probs = vpl_softmax(scaled, causal_mask=False)["output"]
                next_id = int(rng.choice(len(probs), p=probs))

            tokens.append(next_id)
            step_logs.append({
                "gen_step": step + 1,
                "context_len": len(window),
                "selected_token_id": next_id,
                "top_prob": round(float(out["probs"][next_id]), 6),
                "vem_steps_executed": out["vem_steps_total"],
            })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "prompt_ids": prompt_ids,
            "generated_ids": tokens,
            "new_tokens": tokens[len(prompt_ids) :],
            "total_time_ms": round(elapsed_ms, 3),
            "steps": step_logs,
        }


def main() -> None:
    poc_root = Path(__file__).resolve().parent.parent
    spec_path = poc_root / "model" / "spec_micro_llm.json"

    with spec_path.open("r", encoding="utf-8") as f:
        spec = json.load(f)

    t_init = time.perf_counter()
    model = VPLMicroTransformer.from_random_weights(spec, seed=42, compile_vpl=True)
    compile_ms = (time.perf_counter() - t_init) * 1000.0

    prompt_ids = [1, 42, 128, 512, 1024, 2048, 3000, 4095]

    # 1. Verify exact numerical parity against pure NumPy reference
    vpl_out = model.forward_vpl(prompt_ids)
    ref_logits = model.forward_reference_numpy(prompt_ids)
    max_err = float(np.max(np.abs(vpl_out["logits"] - ref_logits)))

    # 2. Run autoregressive generation
    gen_res = model.generate(prompt_ids, max_new_tokens=5, temperature=0.0)

    report_path = poc_root / "results" / "micro_llm_generation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "spec": spec,
        "vpl_compilation_ms": round(compile_ms, 3),
        "compiled_vpl_subprograms": len(model.vpl_programs),
        "parity_check": {
            "max_abs_logit_error": max_err,
            "passed": bool(max_err < 1e-10),
        },
        "generation": gen_res,
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"VPL Micro-LLM ({spec['context_length']} ctx / {spec['vocab_size']} vocab, {spec['n_layers']}L-{spec['d_model']}D)")
    print(f"Compiled VPL Subprograms : {len(model.vpl_programs)} (in {compile_ms:.1f} ms)")
    print(f"Max Logit Error vs NumPy : {max_err:.3e}")
    print(f"Prompt Token IDs         : {prompt_ids}")
    print(f"Autoregressive New IDs   : {gen_res['new_tokens']} (in {gen_res['total_time_ms']:.1f} ms)")
    print(f"Saved report to          : {report_path}")


if __name__ == "__main__":
    main()
