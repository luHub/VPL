"""
vpl_layer2.py — System 2 Deliberative Reasoning & Online English Generator
For VPL Spatial Computer v2 (Pure Python, Zero External ML Dependencies):
  1. Episodic Knowledge Graph & Multi-Hop Tree-of-Thought Beam Search
  2. Online 3-Gram + Hebbian Fast-Weight English Sentence Generator & Q&A
  3. Kalman Surprise (e_t) Upward Interrupt Bridge
  4. Counterfactual Code-Forge Critic (AVOID_<ERROR> decomposition)
  5. REM Sleep Policy Distillation & Synaptic Pruning ([D])
"""

import json
import math
import os
import random
import re
import subprocess
import threading
import time
from collections import defaultdict, deque

def fp32_to_q88(val: float) -> int:
    clamped = max(-128.0, min(127.996, float(val)))
    return int(round(clamped * 256.0))

def q88_to_fp32(q_val: int) -> float:
    return float(q_val) / 256.0

def speak_system2_english(text: str) -> None:
    """Non-blocking offline neural English speech via Piper TTS (falls back to espeak-ng)."""
    spoken = text.split("]", 1)[-1].strip() if "]" in text else text
    if "(Path:" in spoken:
        spoken = spoken.split("(Path:", 1)[0].strip()
    if not spoken:
        return

    voice_dir = os.path.join(os.path.dirname(__file__), "voices")
    model_path = os.path.join(voice_dir, "en_US-lessac-medium.onnx")

    def _run_tts():
        try:
            if os.path.exists(model_path):
                p1 = subprocess.Popen(
                    ["piper", "--model", model_path, "--output-raw"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                p2 = subprocess.Popen(
                    ["paplay", "--raw", "--rate=22050", "--format=s16le", "--channels=1"],
                    stdin=p1.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if p1.stdin:
                    p1.stdin.write(spoken.encode("utf-8"))
                    p1.stdin.close()
                p2.wait(timeout=15)
                return
        except Exception:
            pass

        try:
            subprocess.run(
                ["espeak-ng", "-s", "168", "-p", "44", spoken],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except Exception:
            pass

    threading.Thread(target=_run_tts, daemon=True).start()


class VPLLayer2Reasoner:
    def __init__(
        self,
        surprise_threshold: float = 0.85,
        max_beam_depth: int = 8,
        corpus_path: str = "vpl_layer2_corpus.json",
    ):
        self.surprise_threshold = surprise_threshold
        self.max_beam_depth = max_beam_depth
        self.corpus_path = corpus_path

        # 1. Symbolic Causal Graph: SRC -> {DST: float_weight}
        self.graph: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.episodic_log: deque = deque(maxlen=256)
        self.avoid_lessons: set[str] = set()

        # 2. Online English N-Gram + Hebbian Fast-Weight Language Model
        self.bigram_weights: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.trigram_weights: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.hebbian_skip: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.sentence_starts: list[str] = []
        self.vocab_count: int = 0

        self.latest_thought: str = "SYSTEM 2 ONLINE: Monitoring Kalman surprise & English corpus..."
        self.distilled_q8_rules: list[dict] = []
        self._lock = threading.RLock()
        self._is_thinking = False
        self._last_seen_cmd: str = ""
        self.code_forge = None
        self.active_l2_policies: dict[str, float] = {}

        self._load_language_memory()


    def attach_code_forge(self, code_forge) -> None:
        self.code_forge = code_forge

    def invoke_l2_policy(self, policy_name: str, state_vec: list[float], low: float, high: float) -> float | None:
        if self.code_forge is None:
            return None
        skill_file = f"vpl_skill_{policy_name.lower()}.py"
        if skill_file not in getattr(self.code_forge, "verified_skills", []):
            return None
        try:
            import numpy as _np
            vec = _np.array((state_vec + [0.0] * 8)[:8], dtype=float)
            ok, _, res = self.code_forge.invoke_skill(policy_name, vec)
            if ok and res and "output" in res and len(res["output"]) > 0:
                val = float(res["output"][0])
                if math.isfinite(val):
                    norm = 0.5 * (math.tanh(val) + 1.0)
                    clamped = round(low + norm * (high - low), 4)
                    self.active_l2_policies[policy_name.upper()] = clamped
                    return clamped
        except Exception:
            pass
        return None

    def _tokenize_english(self, text: str) -> list[str]:
        tokens = re.findall(r"[A-Za-z0-9']+", text.lower())
        return [t for t in tokens if len(t) <= 24]

    def ingest_sentence(self, text: str, surprise_gain: float = 1.0, save: bool = True) -> int:
        """Learns 2-gram, 3-gram, and Hebbian skip-associations online from English text."""
        if not text or "->" in text or "=>" in text or "/" in text or "http" in text.lower():
            return 0
        low_txt = text.lower()
        if any(junk in low_txt for junk in ("jump to content", "search donations", "citation needed", "main menu", "create account", "log in", "retrieved ")):
            return 0
        upper_prefix = text.strip().upper().split(" ", 1)[0]
        if upper_prefix in ("ASK", "THINK", "CODE", "RUN", "BIND", "DEEP", "RULES", "SAVE", "MITOSIS", "CURIOSITY"):
            return 0

        tokens = self._tokenize_english(text)
        if len(tokens) < 2:
            return 0

        lr = min(3.0, max(0.5, surprise_gain))
        with self._lock:
            if tokens[0].isalpha() and len(tokens[0]) >= 2:
                self.sentence_starts.append(tokens[0])
            if len(self.sentence_starts) > 512:
                self.sentence_starts.pop(0)

            for i, w1 in enumerate(tokens):
                if i + 1 < len(tokens):
                    w2 = tokens[i + 1]
                    self.bigram_weights[w1][w2] = min(32.0, self.bigram_weights[w1][w2] + 1.0 * lr)
                if i + 2 < len(tokens):
                    w2, w3 = tokens[i + 1], tokens[i + 2]
                    self.trigram_weights[(w1, w2)][w3] = min(32.0, self.trigram_weights[(w1, w2)][w3] + 1.5 * lr)
                for j in range(i + 1, min(len(tokens), i + 5)):
                    dist_decay = 1.0 / (j - i)
                    self.hebbian_skip[w1][tokens[j]] = min(16.0, self.hebbian_skip[w1][tokens[j]] + 0.4 * dist_decay * lr)

            self.vocab_count = len(self.bigram_weights)

        if save:
            for src in list(self.graph.keys()):
                if len(self.graph[src]) > 12:
                    self.graph[src] = dict(sorted(self.graph[src].items(), key=lambda x: x[1], reverse=True)[:12])
            self._save_language_memory()
        return len(tokens)

    def generate_english_sentence(self, seed_word: str = "", max_words: int = 16, temperature: float = 0.75) -> str:
        """Generates an original English sentence using 3-gram/2-gram transitions + Hebbian pull."""
        with self._lock:
            if not self.bigram_weights:
                return ""

            seed = re.sub(r"[^a-z0-9']", "", seed_word.lower())
            topic_bias: set[str] = set()
            if seed.upper() in self.graph:
                for nbr in self.graph[seed.upper()]:
                    topic_bias.add(nbr.lower())

            valid_starts = [s for s in self.sentence_starts if s.isalpha() and len(s) >= 2]
            nbr_in_vocab = [n for n in topic_bias if n in self.bigram_weights]
            related_words = [
                w for w, score in sorted(self.hebbian_skip.get(seed, {}).items(), key=lambda x: x[1], reverse=True)[:12]
                if w in self.bigram_weights and w.isalpha() and len(w) >= 3
            ]
            if seed and seed in self.bigram_weights:
                curr = seed
            elif related_words:
                curr = random.choice(related_words)
            elif nbr_in_vocab:
                curr = random.choice(nbr_in_vocab)
            elif valid_starts:
                curr = random.choice(valid_starts)
            else:
                curr = random.choice(list(self.bigram_weights.keys()))

            words = [curr]
            prev = ""

            for _ in range(max_words - 1):
                candidates: dict[str, float] = defaultdict(float)

                if prev and (prev, curr) in self.trigram_weights:
                    for nxt, w in list(self.trigram_weights[(prev, curr)].items()):
                        candidates[nxt] += w * 2.2

                for nxt, w in list(self.bigram_weights.get(curr, {}).items()):
                    candidates[nxt] += w * 1.0

                if seed and seed in self.hebbian_skip:
                    for nxt in list(candidates.keys()):
                        if nxt in self.hebbian_skip[seed]:
                            candidates[nxt] += self.hebbian_skip[seed][nxt] * 0.85
                        if nxt in topic_bias:
                            candidates[nxt] += 1.5

                if not candidates:
                    break

                if len(words) >= 2 and words[-2] in candidates:
                    candidates[words[-2]] *= 0.15
                if curr in candidates:
                    candidates[curr] *= 0.05

                items = list(candidates.items())
                weights = [max(1e-4, w ** (1.0 / max(0.25, temperature))) for _, w in items]
                total = sum(weights)
                r = random.uniform(0, total)
                acc = 0.0
                chosen = items[0][0]
                for (tok, _), wt in zip(items, weights):
                    acc += wt
                    if acc >= r:
                        chosen = tok
                        break

                words.append(chosen)
                prev, curr = curr, chosen

            while len(words) > 3 and words[-1] in {"the", "a", "an", "to", "of", "and", "in", "on", "for", "with", "by", "as", "that"}:
                words.pop()
            return " ".join(words).capitalize() + "." 

    def _save_language_memory(self) -> None:
        try:
            with self._lock:
                payload = {
                    "sentence_starts": self.sentence_starts[-256:],
                    "bigram": {k: dict(v) for k, v in list(self.bigram_weights.items())[:80000]},
                    "trigram": {f"{k[0]}|{k[1]}": dict(v) for k, v in list(self.trigram_weights.items())[:80000]},
                    "hebbian_skip": {k: dict(v) for k, v in list(self.hebbian_skip.items())[:80000]},
                }
            with open(self.corpus_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception:
            pass

    def _load_language_memory(self) -> None:
        if not os.path.exists(self.corpus_path):
            return
        try:
            with open(self.corpus_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            with self._lock:
                self.sentence_starts = payload.get("sentence_starts", [])
                for k, d in payload.get("bigram", {}).items():
                    for nxt, w in d.items():
                        self.bigram_weights[k][nxt] = float(w)
                for k_str, d in payload.get("trigram", {}).items():
                    if "|" in k_str:
                        a, b = k_str.split("|", 1)
                        for nxt, w in d.items():
                            self.trigram_weights[(a, b)][nxt] = float(w)
                for k, d in payload.get("hebbian_skip", {}).items():
                    for nxt, w in d.items():
                        self.hebbian_skip[k][nxt] = float(w)
                self.vocab_count = len(self.bigram_weights)
        except Exception:
            pass

    def sync_from_text_reader(self, text_reader) -> int:
        if text_reader is None:
            return 0
        with text_reader.lock:
            snapshot = dict(text_reader.rule_graph)
            last_cmd = getattr(text_reader, "last_command", "")

        if last_cmd and last_cmd != self._last_seen_cmd:
            self._last_seen_cmd = last_cmd
            self.ingest_sentence(last_cmd, surprise_gain=1.1, save=True)

        with self._lock:
            for src_raw, rhs_raw in snapshot.items():
                src = str(src_raw).strip().upper()
                rhs = str(rhs_raw).strip().upper()
                if not src or not rhs:
                    continue
                if "AVOID_" in rhs:
                    self.avoid_lessons.add(rhs)
                hops = [src] + [p.strip() for p in rhs.replace("=>", "->").split("->") if p.strip()]
                for a, b in zip(hops, hops[1:]):
                    if a != b:
                        self.graph[a][b] = max(self.graph[a][b], 1.0)
            return len(self.graph)

    def ingest_rule(self, src: str, dst: str, weight: float = 1.2) -> None:
        s, d = src.strip().upper(), dst.strip().upper()
        if not s or not d or s == d:
            return
        with self._lock:
            self.graph[s][d] = min(16.0, self.graph[s][d] + weight)
            self.episodic_log.append((time.time(), s, d, weight))

    def tree_of_thought_search(self, start_token: str, depth: int = 8, beam_width: int = 3) -> list[str]:
        root = start_token.strip().upper()
        with self._lock:
            if root not in self.graph:
                return [root]
            beams: list[tuple[float, list[str]]] = [(0.0, [root])]
            best_path = [root]
            best_score = -1.0

            for _ in range(depth):
                candidates: list[tuple[float, list[str]]] = []
                for score, path in beams:
                    curr = path[-1]
                    for nxt, w in self.graph.get(curr, {}).items():
                        if nxt in path:
                            continue
                        policy_bonus = self.invoke_l2_policy("L2_GRAPH_SCORER", [w, score, len(path) / 8.0, self.vocab_count / 500.0], 0.05, 2.50)
                        new_score = score + (policy_bonus if policy_bonus is not None else math.log1p(w))
                        new_path = path + [nxt]
                        candidates.append((new_score, new_path))
                        if new_score > best_score:
                            best_score = new_score
                            best_path = new_path
                if not candidates:
                    break
                candidates.sort(key=lambda x: x[0], reverse=True)
                beams = candidates[:beam_width]
            return best_path

    def verbalize_chain(self, chain: list[str], proto_word: str = "", surprise_et: float = 0.0) -> str:
        """Combines multi-hop symbolic reasoning with an original generated English sentence."""
        seed = chain[0] if chain else ""
        english_line = self.generate_english_sentence(seed_word=seed, max_words=14)
        prefix = f"({proto_word}) " if proto_word else ""

        if english_line and len(chain) >= 2:
            return f"[L2 | e_t={surprise_et:.2f}] {prefix}{english_line} [{' => '.join(chain[:4])}]"
        elif english_line:
            return f"[L2 | e_t={surprise_et:.2f}] {prefix}{english_line}"
        elif len(chain) >= 2:
            return f"[L2 | e_t={surprise_et:.2f}] {prefix}{len(chain)-1}-hop chain: {' => '.join(chain)}"
        return f"[L2 | e_t={surprise_et:.2f}] Observing '{seed}'; feed text via READ to build vocabulary."


    def summarize_file(self, filepath: str, num_sentences: int = 3, text_reader=None) -> str:
        """Extracts the top key sentences from a .txt, .pdf, or .epub file using word centrality."""
        from .train_book import extract_text_from_file, STOP_WORDS
        if not os.path.exists(filepath):
            alt_path = os.path.join(os.path.dirname(__file__), filepath)
            if os.path.exists(alt_path):
                filepath = alt_path
            else:
                return f"[L2 SUMMARY] File not found: {filepath}"

        raw_text = extract_text_from_file(filepath)
        clean_text = re.sub(r"\s+", " ", raw_text)
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text)
            if 6 <= len(s.split()) <= 40 and "http" not in s.lower()
        ]
        if not sentences:
            return "[L2 SUMMARY] No readable prose sentences found in file."

        # Score word importance across the document
        freq: dict[str, int] = defaultdict(int)
        for s in sentences:
            for w in self._tokenize_english(s):
                if w not in STOP_WORDS and len(w) >= 4:
                    freq[w] += 1

        # Score each sentence by normalized keyword salience
        scored: list[tuple[float, int, str]] = []
        for idx, s in enumerate(sentences):
            toks = [w for w in self._tokenize_english(s) if w not in STOP_WORDS and len(w) >= 4]
            if not toks:
                continue
            score = sum(freq[w] for w in set(toks)) / (len(s.split()) ** 0.65)
            scored.append((score, idx, s))
            self.ingest_sentence(s, surprise_gain=1.15, save=False)

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen: list[tuple[int, str]] = []
        seen_words: set[str] = set()
        for _, idx, s in scored:
            w_set = {w for w in self._tokenize_english(s) if w not in STOP_WORDS and len(w) >= 4}
            if len(w_set - seen_words) >= 2:
                chosen.append((idx, s))
                seen_words |= w_set
            if len(chosen) >= num_sentences:
                break

        chosen.sort(key=lambda x: x[0])
        summary_body = " ".join(s for _, s in chosen)
        self._save_language_memory()
        out = f"[L2 SUMMARY | {os.path.basename(filepath)}] {summary_body}"
        with self._lock:
            self.latest_thought = out
        return out

    def answer_question(self, question: str, text_reader=None) -> str:
        question = question.strip()
        if question.upper().startswith("ASK "):
            question = question[4:].strip()
        """Extracts key concepts from a user question, traces multi-hop paths, and composes a reply."""
        stop_words = {
            "what", "who", "how", "why", "when", "where", "is", "are", "was", "were",
            "do", "does", "did", "the", "a", "an", "to", "of", "and", "in", "on",
            "for", "with", "about", "can", "you", "tell", "me", "that", "this", "these",
            "those", "have", "has", "had", "from", "they", "them", "their", "there",
            "which", "when", "will", "would", "could", "should", "into", "upon", "over",
            "under", "after", "before", "also", "only", "just", "very", "such", "some",
            "more", "most", "other", "than", "then", "been", "being", "having", "each", "whom", "whose", "where", "there", "here",
        }
        tokens = [t for t in self._tokenize_english(question) if t not in stop_words and len(t) > 1]

        if not tokens:
            return "[L2 ANSWER] Please include a topic word in your question."

        seed = tokens[0].upper()
        best_chain = [seed]
        for tok in tokens:
            cand = self.tree_of_thought_search(tok.upper(), depth=6)
            if len(cand) > len(best_chain):
                best_chain = cand
                seed = tok.upper()

        # Neuro-Symbolic Critic (v3): Audition 4 associative candidates & score against logic graph
        valid_context = {tok.lower() for tok in tokens} | {n.lower() for n in best_chain}
        valid_context |= set(list(self.hebbian_skip.get(seed.lower(), {}).keys())[:20])
        best_cand = ""
        best_fit = -1.0
        for _ in range(4):
            cand = self.generate_english_sentence(seed_word=seed, max_words=16, temperature=0.65)
            if not cand:
                continue
            c_words = set(self._tokenize_english(cand))
            overlap = len(c_words & valid_context)
            fit = overlap * 2.0 + (1.0 if 6 <= len(c_words) <= 15 else 0.0)
            if fit > best_fit:
                best_fit = fit
                best_cand = cand
        english_reply = best_cand
        if len(best_chain) >= 2 and english_reply:
            ans = f"[L2 ANSWER] {english_reply} (Path: {' => '.join(best_chain[:4])})"
        elif len(best_chain) >= 2:
            ans = f"[L2 ANSWER] From memory: {' => '.join(best_chain)}."
        elif english_reply:
            if seed.lower() not in self.bigram_weights:
                ans = f"[L2 ANSWER] No memory of '{seed}' yet — free-associating: {english_reply}"
            else:
                ans = f"[L2 ANSWER] {english_reply}" 
        else:
            ans = f"[L2 ANSWER] I don't know about '{seed}' yet—teach me with '{seed} -> ...' or READ a text!"

        # Crystallization Hook: Promote high-scoring associative links into symbolic A -> B rules
        crystallized_tag = ""
        if best_fit >= 4.0 and english_reply:
            reply_tokens = [
                w.upper() for w in self._tokenize_english(english_reply)
                if w not in stop_words and len(w) >= 4 and w.upper() != seed and w.upper() not in best_chain
            ]
            if reply_tokens:
                # Pick the highest Hebbian-weighted concept from the winning answer
                hebb_scores = self.hebbian_skip.get(seed.lower(), {})
                target_concept = max(reply_tokens, key=lambda tok: hebb_scores.get(tok.lower(), 0.1))
                self.ingest_rule(seed, target_concept, weight=1.6)
                if text_reader is not None:
                    with text_reader.lock:
                        if seed not in text_reader.rule_graph:
                            text_reader.rule_graph[seed] = target_concept
                        elif target_concept not in text_reader.rule_graph[seed]:
                            text_reader.rule_graph[seed] = f"{text_reader.rule_graph[seed]} -> {target_concept}"
                crystallized_tag = f" [CRYSTALLIZED: {seed} -> {target_concept}]"
                ans += crystallized_tag

        with self._lock:
            self.latest_thought = ans
        return ans

    def on_kalman_interrupt(
        self,
        surprise_et: float,
        seed_concept: str,
        proto_word: str = "",
        enable_tts: bool = True,
    ) -> None:
        dyn_gate = self.invoke_l2_policy("L2_SURPRISE_GATE", [surprise_et, len(self.graph) / 100.0, self.vocab_count / 500.0], 0.35, 1.75)
        if dyn_gate is not None:
            self.surprise_threshold = dyn_gate
        if self._is_thinking or surprise_et < self.surprise_threshold or not seed_concept:
            return

        self._is_thinking = True
        self.surprise_threshold = min(1.85, self.surprise_threshold * 1.06)

        def _deliberate():
            try:
                chain = self.tree_of_thought_search(seed_concept, depth=self.max_beam_depth)
                thought = self.verbalize_chain(chain, proto_word, surprise_et)
                with self._lock:
                    self.latest_thought = thought
                print(f"\n{thought}")
                if enable_tts and ("[L2 |" in thought):
                    speak_system2_english(thought)
            except Exception as exc:
                print(f"\n[L2 WARN] Deliberation skipped: {exc}")
            finally:
                self._is_thinking = False
                self.surprise_threshold = max(0.75, self.surprise_threshold * 0.92)

        threading.Thread(target=_deliberate, daemon=True).start()

    def counterfactual_code_critic(self, topic: str, forge_msg: str, text_reader=None) -> str:
        err_tag = forge_msg.split("(")[-1].split(")")[0].strip().upper() if "(" in forge_msg else "AST_ERR"
        avoid_key = f"AVOID_{err_tag}"
        with self._lock:
            self.avoid_lessons.add(avoid_key)

        chain = self.tree_of_thought_search(topic, depth=4)
        sub_goal = chain[-1] if len(chain) > 1 else "DAMP_HARMONIC"
        critique = f"[L2 CRITIC] {avoid_key} on '{topic}' -> Decompose via {sub_goal}"
        self.latest_thought = critique

        if text_reader is not None:
            with text_reader.lock:
                text_reader.rule_graph[topic.upper()] = f"{sub_goal} -> SAFE_RETRY"
        return critique

    def rem_sleep_distill(self, text_reader=None, save_dir: str = ".") -> list[dict]:
        """
        REM Sleep Consolidation ([D]):
          1. Homeostatic synaptic decay & winner-take-all conflict pruning on graph edges
          2. Compiles strongest multi-hop FP32 chains into 1-hop Q8.8 fast rules
          3. Prunes weak noisy word transitions in the English N-gram matrix
        """
        self.sync_from_text_reader(text_reader)
        compiled: list[dict] = []
        pruned_edges = 0

        with self._lock:
            # 1. Homeostatic Synaptic Decay & Winner-Take-All Conflict Pruning
            for src in list(self.graph.keys()):
                edges = self.graph[src]
                for dst in list(edges.keys()):
                    edges[dst] *= 0.97  # gentle forgetting curve for unused edges
                    if edges[dst] < 0.30:
                        del edges[dst]
                        pruned_edges += 1

                # Keep top 3 strongest outgoing causal targets per concept (conflict pruning)
                if len(edges) > 3:
                    ranked = sorted(edges.items(), key=lambda x: x[1], reverse=True)
                    for weak_dst, _ in ranked[3:]:
                        del edges[weak_dst]
                        pruned_edges += 1

                if not edges:
                    del self.graph[src]

            # 2. Compile strongest surviving multi-hop chains into 1-hop Q8.8 reflexes
            for root in list(self.graph.keys())[:300]:
                path = self.tree_of_thought_search(root, depth=5)
                if len(path) >= 3:
                    target = path[-1]
                    avg_w = sum(self.graph[a][b] for a, b in zip(path, path[1:])) / (len(path) - 1)
                    q8_w = fp32_to_q88(avg_w)
                    self.graph[root][target] = max(self.graph[root][target], q88_to_fp32(q8_w))
                    compiled.append({
                        "src": root,
                        "dst": target,
                        "hops": len(path) - 1,
                        "via": " -> ".join(path),
                        "q8_8_weight": q8_w,
                    })

            # Sync pruned & consolidated rules back into text_reader.rule_graph
            if text_reader is not None:
                with text_reader.lock:
                    for k in list(text_reader.rule_graph.keys()):
                        if k.upper() not in self.graph and not k.startswith("AVOID_"):
                            del text_reader.rule_graph[k]
                    for item in compiled:
                        s, d = item["src"], item["dst"]
                        if s not in text_reader.rule_graph:
                            text_reader.rule_graph[s] = d

            # 3. Synaptic pruning on weak English bigram edges (< 0.35)
            for w1 in list(self.bigram_weights.keys()):
                for w2 in list(self.bigram_weights[w1].keys()):
                    self.bigram_weights[w1][w2] *= 0.92
                    if self.bigram_weights[w1][w2] < 0.12:
                        del self.bigram_weights[w1][w2]
                if not self.bigram_weights[w1]:
                    del self.bigram_weights[w1]

            self.distilled_q8_rules = compiled
            out_path = os.path.join(save_dir, "vpl_layer2_q8_policy.json")
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump({"distilled_q8_rules": compiled}, f, indent=2)
            except Exception:
                pass

        self._save_language_memory()
        self.latest_thought = (
            f"[L2 REM] Compiled {len(compiled)} Q8.8 | Pruned {pruned_edges} weak edges | Vocab={self.vocab_count}W"
        )
        return compiled

