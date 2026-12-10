"""
Phase 6/8: Pure-NumPy Micro-LLM Trainer & VPL-VEM Inference Validator
Trains on atomic-tokenized (PROMPT -> VPL) sequences (~24 tokens each) so the
2-layer transformer learns exact dimension copying (rows R cols C -> REGION x[C]; REGION y[R])
and complete HALT; termination in ~15 seconds.

Location: poc/vpl_llm/reference/train.py
"""

import time
from pathlib import Path
import numpy as np

from poc.vpl_llm.model.tokenizer import VPLDomainTokenizer, generate_synthetic_vpl_dataset
from poc.vpl_llm.translator.vpl_transformer import VPLMicroTransformer, _sinusoidal_positions


def _rms_norm_forward_backward(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6):
    ms = np.mean(x**2, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_hat = x * inv_rms
    return x_hat * gamma, (x, x_hat, inv_rms, gamma)


def _rms_norm_backward(dout: np.ndarray, cache):
    x, x_hat, inv_rms, gamma = cache
    dgamma = np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dx_hat = dout * gamma
    dx = inv_rms * (dx_hat - x_hat * np.mean(dx_hat * x_hat, axis=-1, keepdims=True))
    return dx, dgamma


def train_vpl_code_generator(
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 0.02,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 2,
    d_ff: int = 128,
    context_length: int = 64,
    vocab_size: int = 4096,
    seed: int = 42,
) -> tuple[dict, dict, VPLDomainTokenizer]:
    tokenizer = VPLDomainTokenizer(target_vocab_size=vocab_size)
    dataset = generate_synthetic_vpl_dataset(num_samples=512, seed=seed)
    encoded_seqs = [tokenizer.encode(s, add_bos=True, add_eos=True) for s in dataset]

    active_ids = sorted({tok_id for seq in encoded_seqs for tok_id in seq})
    inactive_mask = np.ones(vocab_size, dtype=bool)
    inactive_mask[active_ids] = False

    spec = {
        "model_name": "vpl_micro_llm_vpl_coder",
        "architecture": "decoder_only_transformer",
        "vocab_size": vocab_size,
        "context_length": context_length,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_head": d_model // n_heads,
        "d_ff": d_ff,
        "norm_eps": 1e-6,
        "activation": "swiglu",
        "norm_type": "rmsnorm",
        "tie_word_embeddings": False,
    }

    rng = np.random.default_rng(seed=seed)
    pos_table = _sinusoidal_positions(context_length, d_model)

    params = {
        "tok_emb": rng.normal(0.0, 0.08, size=(vocab_size, d_model)),
        "norm_final": np.ones((d_model,), dtype=np.float64),
        "lm_head_W": rng.normal(0.0, 0.08, size=(vocab_size, d_model)),
        "lm_head_b": np.zeros((vocab_size,), dtype=np.float64),
    }
    params["lm_head_b"][inactive_mask] = -10.0

    for l in range(n_layers):
        params[f"l{l}_norm_attn"] = np.ones((d_model,), dtype=np.float64)
        params[f"l{l}_Wq"] = rng.normal(0.0, 0.08, size=(d_model, d_model))
        params[f"l{l}_bq"] = np.zeros((d_model,), dtype=np.float64)
        params[f"l{l}_Wk"] = rng.normal(0.0, 0.08, size=(d_model, d_model))
        params[f"l{l}_bk"] = np.zeros((d_model,), dtype=np.float64)
        params[f"l{l}_Wv"] = rng.normal(0.0, 0.08, size=(d_model, d_model))
        params[f"l{l}_bv"] = np.zeros((d_model,), dtype=np.float64)
        params[f"l{l}_Wo"] = rng.normal(0.0, 0.08, size=(d_model, d_model))
        params[f"l{l}_bo"] = np.zeros((d_model,), dtype=np.float64)
        params[f"l{l}_norm_ffn"] = np.ones((d_model,), dtype=np.float64)
        params[f"l{l}_W_gate"] = rng.normal(0.0, 0.08, size=(d_ff, d_model))
        params[f"l{l}_b_gate"] = np.zeros((d_ff,), dtype=np.float64)
        params[f"l{l}_W_up"] = rng.normal(0.0, 0.08, size=(d_ff, d_model))
        params[f"l{l}_b_up"] = np.zeros((d_ff,), dtype=np.float64)
        params[f"l{l}_W_down"] = rng.normal(0.0, 0.08, size=(d_model, d_ff))
        params[f"l{l}_b_down"] = np.zeros((d_model,), dtype=np.float64)

    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    H = n_heads
    d_head = d_model // H
    scale = 1.0 / np.sqrt(float(d_head))

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        batch_loss = 0.0

        batch_indices = rng.integers(0, len(encoded_seqs), size=batch_size)
        for idx_seq in batch_indices:
            seq = encoded_seqs[int(idx_seq)][:context_length]
            inp = seq[:-1]
            tgt = seq[1:]
            T = len(inp)
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            caches = []

            x = params["tok_emb"][inp] + pos_table[:T]
            for l in range(n_layers):
                x_res1 = x
                hn, rms1_cache = _rms_norm_forward_backward(x, params[f"l{l}_norm_attn"])
                Q = hn @ params[f"l{l}_Wq"].T + params[f"l{l}_bq"]
                K = hn @ params[f"l{l}_Wk"].T + params[f"l{l}_bk"]
                V = hn @ params[f"l{l}_Wv"].T + params[f"l{l}_bv"]

                Qh = Q.reshape(T, H, d_head).transpose(1, 0, 2)
                Kh = K.reshape(T, H, d_head).transpose(1, 0, 2)
                Vh = V.reshape(T, H, d_head).transpose(1, 0, 2)

                probs_h = np.zeros((H, T, T), dtype=np.float64)
                ctx_h = np.zeros_like(Qh)
                for h in range(H):
                    sc = (Qh[h] @ Kh[h].T) * scale
                    sc[mask] = -1e9
                    ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
                    pr = ex / np.sum(ex, axis=-1, keepdims=True)
                    probs_h[h] = pr
                    ctx_h[h] = pr @ Vh[h]

                concat = ctx_h.transpose(1, 0, 2).reshape(T, d_model)
                attn_out = concat @ params[f"l{l}_Wo"].T + params[f"l{l}_bo"]
                x = x_res1 + attn_out

                x_res2 = x
                fn, rms2_cache = _rms_norm_forward_backward(x, params[f"l{l}_norm_ffn"])
                g = fn @ params[f"l{l}_W_gate"].T + params[f"l{l}_b_gate"]
                u = fn @ params[f"l{l}_W_up"].T + params[f"l{l}_b_up"]
                sig = 1.0 / (1.0 + np.exp(-np.clip(g, -20, 20)))
                silu = g * sig
                swiglu = silu * u
                ffn_out = swiglu @ params[f"l{l}_W_down"].T + params[f"l{l}_b_down"]
                x = x_res2 + ffn_out

                caches.append((hn, rms1_cache, Qh, Kh, Vh, probs_h, concat, fn, rms2_cache, g, u, sig, silu, swiglu))

            xf, rms_f_cache = _rms_norm_forward_backward(x, params["norm_final"])
            logits = xf @ params["lm_head_W"].T + params["lm_head_b"]

            ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            batch_loss += -np.mean(np.log(probs[np.arange(T), tgt] + 1e-12)) / batch_size

            dlogits = probs.copy()
            dlogits[np.arange(T), tgt] -= 1.0
            dlogits /= (T * batch_size)

            grads["lm_head_W"] += dlogits.T @ xf
            grads["lm_head_b"] += np.sum(dlogits, axis=0)
            dxf = dlogits @ params["lm_head_W"]
            dx, dnorm_f = _rms_norm_backward(dxf, rms_f_cache)
            grads["norm_final"] += dnorm_f

            for l in reversed(range(n_layers)):
                hn, rms1_cache, Qh, Kh, Vh, probs_h, concat, fn, rms2_cache, g, u, sig, silu, swiglu = caches[l]

                grads[f"l{l}_W_down"] += dx.T @ swiglu
                grads[f"l{l}_b_down"] += np.sum(dx, axis=0)
                dswiglu = dx @ params[f"l{l}_W_down"]

                du = dswiglu * silu
                dsilu = dswiglu * u
                dg = dsilu * (sig + g * sig * (1.0 - sig))

                grads[f"l{l}_W_gate"] += dg.T @ fn
                grads[f"l{l}_b_gate"] += np.sum(dg, axis=0)
                grads[f"l{l}_W_up"] += du.T @ fn
                grads[f"l{l}_b_up"] += np.sum(du, axis=0)

                dfn = dg @ params[f"l{l}_W_gate"] + du @ params[f"l{l}_W_up"]
                dx_res2, dnorm_ffn = _rms_norm_backward(dfn, rms2_cache)
                grads[f"l{l}_norm_ffn"] += dnorm_ffn
                dx = dx + dx_res2

                grads[f"l{l}_Wo"] += dx.T @ concat
                grads[f"l{l}_bo"] += np.sum(dx, axis=0)
                dconcat = dx @ params[f"l{l}_Wo"]
                dctx_h = dconcat.reshape(T, H, d_head).transpose(1, 0, 2)

                dQh = np.zeros_like(Qh)
                dKh = np.zeros_like(Kh)
                dVh = np.zeros_like(Vh)
                for h in range(H):
                    pr = probs_h[h]
                    dVh[h] = pr.T @ dctx_h[h]
                    dpr = dctx_h[h] @ Vh[h].T
                    dsc = pr * (dpr - np.sum(dpr * pr, axis=-1, keepdims=True))
                    dsc[mask] = 0.0
                    dQh[h] = (dsc @ Kh[h]) * scale
                    dKh[h] = (dsc.T @ Qh[h]) * scale

                dQ = dQh.transpose(1, 0, 2).reshape(T, d_model)
                dK = dKh.transpose(1, 0, 2).reshape(T, d_model)
                dV = dVh.transpose(1, 0, 2).reshape(T, d_model)

                grads[f"l{l}_Wq"] += dQ.T @ hn
                grads[f"l{l}_bq"] += np.sum(dQ, axis=0)
                grads[f"l{l}_Wk"] += dK.T @ hn
                grads[f"l{l}_bk"] += np.sum(dK, axis=0)
                grads[f"l{l}_Wv"] += dV.T @ hn
                grads[f"l{l}_bv"] += np.sum(dV, axis=0)

                dhn = dQ @ params[f"l{l}_Wq"] + dK @ params[f"l{l}_Wk"] + dV @ params[f"l{l}_Wv"]
                dx_res1, dnorm_attn = _rms_norm_backward(dhn, rms1_cache)
                grads[f"l{l}_norm_attn"] += dnorm_attn
                dx = dx + dx_res1

            np.add.at(grads["tok_emb"], inp, dx)

        lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))
        for k in params:
            g_clipped = np.clip(grads[k], -1.0, 1.0)
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g_clipped
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g_clipped**2)
            m_hat = m_adam[k] / (1.0 - beta1**step)
            v_hat = v_adam[k] / (1.0 - beta2**step)
            params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + adam_eps)

        if step % 80 == 0 or step == 1:
            print(f"Step {step:3d}/{steps} | Cross-Entropy Loss: {batch_loss:.4f}")

    train_sec = time.perf_counter() - t0
    print(f"Training completed in {train_sec:.2f}s")

    structured_weights = {
        "tok_emb": params["tok_emb"],
        "norm_final": params["norm_final"],
        "lm_head_W": params["lm_head_W"],
        "lm_head_b": params["lm_head_b"],
        "layers": [],
    }
    for l in range(n_layers):
        structured_weights["layers"].append({
            "norm_attn": params[f"l{l}_norm_attn"],
            "Wq": params[f"l{l}_Wq"],
            "bq": params[f"l{l}_bq"],
            "Wk": params[f"l{l}_Wk"],
            "bk": params[f"l{l}_bk"],
            "Wv": params[f"l{l}_Wv"],
            "bv": params[f"l{l}_bv"],
            "Wo": params[f"l{l}_Wo"],
            "bo": params[f"l{l}_bo"],
            "norm_ffn": params[f"l{l}_norm_ffn"],
            "W_gate": params[f"l{l}_W_gate"],
            "b_gate": params[f"l{l}_b_gate"],
            "W_up": params[f"l{l}_W_up"],
            "b_up": params[f"l{l}_b_up"],
            "W_down": params[f"l{l}_W_down"],
            "b_down": params[f"l{l}_b_down"],
        })

    return spec, structured_weights, tokenizer


def main() -> None:
    poc_root = Path(__file__).resolve().parent.parent
    spec, weights, tokenizer = train_vpl_code_generator(steps=400)

    npz_path = poc_root / "reference" / "model_weights.npz"
    flat_save = {
        "tok_emb": weights["tok_emb"],
        "norm_final": weights["norm_final"],
        "lm_head_W": weights["lm_head_W"],
        "lm_head_b": weights["lm_head_b"],
    }
    for idx, lyr in enumerate(weights["layers"]):
        for k, val in lyr.items():
            flat_save[f"l{idx}_{k}"] = val
    np.savez_compressed(npz_path, **flat_save)
    tokenizer.save(poc_root / "model" / "vocabulary.json")

    vpl_model = VPLMicroTransformer(spec=spec, weights=weights, compile_vpl=True)
    eos_id = tokenizer.token_to_id["<EOS>"]

    test_prompts = [
        "PROMPT: linear layer rows 8 cols 4 -> VPL:",
        "PROMPT: norm block rows 16 cols 16 -> VPL:",
        "PROMPT: attention probs rows 32 cols 32 -> VPL:",
    ]

    print()
    print("--- VPL-VEM Autoregressive Code Synthesis Test ---")
    for prompt in test_prompts:
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        gen_res = vpl_model.generate(prompt_ids, max_new_tokens=20, temperature=0.0)
        out_ids = gen_res["generated_ids"]
        if eos_id in out_ids:
            out_ids = out_ids[: out_ids.index(eos_id)]
        generated_vpl = tokenizer.decode(out_ids, skip_special=True)
        print(f"Input  : {prompt}")
        print(f"Output : {generated_vpl}")
        print()


if __name__ == "__main__":
    main()
