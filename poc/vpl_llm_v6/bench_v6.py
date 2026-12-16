import gc
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poc.vpl_llm_v5.runtime.vpl_hybrid_engine import VPLHybridEngine

BENCH_CONFIGS = [
    ("Qwen2.5-0.5B (CPU Only)", "./models/qwen2.5-0.5b-vplq4", 0, 64),
    ("Qwen2.5-0.5B (Full GTX 980M)", "./models/qwen2.5-0.5b-vplq4", 24, 64),
    ("Qwen2.5-7B (CPU Only)", "./models/qwen2.5-7b-vplq4", 0, 48),
    ("Qwen2.5-7B (22/28 GTX 980M)", "./models/qwen2.5-7b-vplq4", 22, 48),
    ("gpt-oss-20B (CPU Only)", "./models/gpt-oss-20b-vplq4", 0, 48),
    ("gpt-oss-20B (7/24 GTX 980M)", "./models/gpt-oss-20b-vplq4", 7, 48),
]

def get_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

def run_benchmark():
    prompt_ids = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 5338, 264, 220, 17, 1494, 220, 17, 12832, 6113, 13, 151645, 198, 151644, 77091, 198]
    print("| Model & Offload | Accelerator | Prefill (29 tok) | Decode Speed | Peak RSS RAM |")
    print("| :--- | :--- | :--- | :--- | :--- |")

    for label, bundle_dir, gpu_layers, gen_tokens in BENCH_CONFIGS:
        if not (Path(bundle_dir) / "vpl_meta.json").exists():
            continue

        gc.collect()
        rt = VPLHybridEngine(bundle_dir, n_gpu_layers=gpu_layers, max_seq_len=512, num_threads=4)
        # Clamp prompt token IDs safely to model vocab_size
        vocab = rt.meta["vocab_size"]
        safe_prompt = [tid % vocab for tid in prompt_ids]

        prefill_ms, final_tps = 0.0, 0.0
        for _, tps, pf_ms, _, _ in rt.generate_stream(safe_prompt, max_new_tokens=gen_tokens, temperature=0.0):
            prefill_ms, final_tps = pf_ms, tps

        rss_gb = get_rss_gb()
        print(f"| **{label}** | {rt.gpu_name} | `{prefill_ms:.0f} ms` | **`{final_tps:.2f} tok/s`** | `{rss_gb:.2f} GB` |")

        del rt
        gc.collect()
        time.sleep(0.5)

if __name__ == "__main__":
    run_benchmark()

