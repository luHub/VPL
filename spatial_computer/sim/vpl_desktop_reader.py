import html as html_lib
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from spatial_computer.night_witch.prune import _is_noisy_token


class VPLDesktopWebReader:
    """Feeds Clipboard text, local files (.pdf/.txt/.md), Python grammar, & Wikipedia/Wiktionary curiosity."""
    def __init__(self, text_reader, watch_clipboard: bool = True, curiosity_enabled: bool = True):
        self.text_reader = text_reader
        self.watch_clipboard = watch_clipboard
        self.curiosity_enabled = curiosity_enabled
        self.visited_topics: set[str] = set()
        self.curiosity_hops = 0
        self.max_curiosity_hops = 16
        self.last_curiosity_time = time.time()

        self._last_clip = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._background_loop, daemon=True)
        self._thread.start()

    def _get_clipboard_linux(self) -> str:
        for cmd in (["xclip", "-o", "-selection", "clipboard"], ["wl-paste", "--no-newline"]):
            try:
                out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=0.4)
                return out.decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
        return ""

    def _sanitize_text(self, text: str) -> str:
        clean = text.replace("$", "").replace("\x00", " ")
        return re.sub(r"\s+", " ", clean).strip()

    def _pick_curiosity_topic(self) -> str | None:
        """Picks a real-world concept from rule_graph (ignoring internal VPL/NPZ/Python tokens)."""
        rules = self.text_reader.rule_graph
        ignored_exact = {
            "WELCOME", "SYSTEM_OK", "REM_SLEEP", "NEUROGENESIS",
            "HELLO", "STATUS", "DREAM", "GROW", "GREETING", "DIAGNOSTIC", "COMMAND",
        }
        internal_jargon = (
            "PYTHON", "SKILL", "AVOID_", "NPZ", "RULES", "FLASH", "KEYS",
            "GEN-", "NODE", "SWARM", "VPL", "HUD", "BRAM", "QSPI", "AST",
        )
        candidates = []

        for k, val in rules.items():
            rhs = val.split("->")[-1].strip().upper()
            for term in (rhs, k.strip().upper()):
                if term in ignored_exact or term in self.visited_topics:
                    continue
                if any(bad in term for bad in internal_jargon):
                    continue
                is_valid = all(c.isalpha() or c in ("-", " ", "_") for c in term)
                if is_valid and 4 <= len(term) <= 22:
                    candidates.append(term.replace("_", " "))

        if candidates:
            return random.choice(candidates)

        seed_topics = [
            "Neuromorphic engineering",
            "Field-programmable gate array",
            "Kuramoto model",
            "Hebbian theory",
            "Resonance",
            "Syntax",
            "Kalman filter",
            "Associative memory",
        ]
        unvisited_seeds = [t for t in seed_topics if t.upper() not in self.visited_topics]
        return random.choice(unvisited_seeds) if unvisited_seeds else None

    def _resolve_knowledge_url(self, topic: str) -> tuple[str, str]:
        """Chooses either Wikipedia (encyclopedic) or Wiktionary (lexical definitions) via OpenSearch API."""
        clean_topic = topic.strip()
        is_single_word = (" " not in clean_topic) and clean_topic.isalpha()
        use_wiktionary = is_single_word and (random.random() < 0.50)

        if use_wiktionary:
            lower_word = clean_topic.lower()
            try:
                q = urllib.parse.quote(lower_word)
                api_url = f"https://wiktionary.org{q}&limit=1&namespace=0&format=json"
                req = urllib.request.Request(
                    api_url,
                    headers={"User-Agent": "VPLSpatialComputer/1.0 (https://github.com)"},
                )
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(data, list) and len(data) >= 4 and len(data[3]) > 0:
                    return "WIKTIONARY", str(data[3][0])
            except Exception:
                pass
            return "WIKTIONARY", f"https://wiktionary.org/wiki/{urllib.parse.quote(lower_word)}"

        proper_title = clean_topic.capitalize()
        try:
            q = urllib.parse.quote(proper_title)
            api_url = f"https://wikipedia.org{q}&limit=1&namespace=0&format=json"
            req = urllib.request.Request(
                api_url,
                headers={"User-Agent": "VPLSpatialComputer/1.0 (https://github.com)"},
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if isinstance(data, list) and len(data) >= 4 and len(data[3]) > 0:
                return "WIKIPEDIA", str(data[3][0])
        except Exception:
            pass

        slug = urllib.parse.quote(proper_title.replace(" ", "_"))
        return "WIKIPEDIA", f"https://wikipedia.org/wiki/{slug}"


    def _fetch_url_internal(
        self,
        url: str,
        tag: str = "FORAGE",
        max_sentences: int = 50,
        pace_sec: float = 0.35,
    ) -> str:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "VPLSpatialComputer/1.0 (https://github.com)"},
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                raw_html = resp.read().decode("utf-8", errors="ignore")
            is_wiktionary = "wiktionary.org" in url.lower()
            cnt = self._stream_sentences(
                raw_html,
                max_sentences=max_sentences,
                pace_sec=pace_sec,
                wiktionary_mode=is_wiktionary,
                topic_hint=url.split("/")[-1],
            )
            msg = f"{tag}: READ {cnt} SENTENCES FROM {url.split('/')[-1][:28]}"
            print(f"[VPL CURIOSITY/FORAGER] {msg}")
            return msg
        except Exception as e:
            return f"FETCH ERROR: {self._sanitize_text(str(e))[:40]}"

    def _background_loop(self):
        while not self._stop.is_set():
            if self.watch_clipboard:
                clip = self._get_clipboard_linux()
                if clip and clip != self._last_clip and len(clip) <= 600:
                    self._last_clip = clip
                    lines = [self._sanitize_text(ln) for ln in clip.splitlines() if ln.strip()][:3]
                    with self.text_reader.lock:
                        self.text_reader.pending_lines.extend([ln[:140] for ln in lines if ln])

            now = time.time()
            if (
                self.curiosity_enabled
                and self.curiosity_hops < self.max_curiosity_hops
                and (now - self.last_curiosity_time > 45.0)
                and not self.text_reader.active_token_queue
            ):
                topic = self._pick_curiosity_topic()
                if topic:
                    self.visited_topics.add(topic.upper())
                    self.curiosity_hops += 1
                    self.last_curiosity_time = now
                    source_name, target_url = self._resolve_knowledge_url(topic)
                    print(f"[VPL CURIOSITY] Exploring {source_name} for: '{topic}' -> {target_url}")
                    self._fetch_url_internal(
                        target_url,
                        tag=f"CURIOUS[{source_name}]({topic})",
                        max_sentences=50,
                        pace_sec=0.35,
                    )

            self._stop.wait(1.0)
    def _extract_pdf_text(self, pdf_path: str) -> str:
        try:
            from pypdf import PdfReader
            reader = PdfReader(pdf_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages[:25])
        except Exception:
            pass
        try:
            import fitz
            doc = fitz.open(pdf_path)
            return "\n".join(doc[i].get_text() for i in range(min(25, len(doc))))
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["pdftotext", "-l", "25", pdf_path, "-"],
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            return out.decode("utf-8", errors="ignore")
        except Exception:
            return ""

    def _extract_python_grammar(self, py_path: str) -> int:
        """Parses a Python (.py) file and extracts structural grammar & inheritance rules."""
        with open(py_path, "r", encoding="utf-8", errors="ignore") as f:
            code_lines = [ln.strip() for ln in f.readlines() if ln.strip()][:160]

        rules_to_add: list[str] = []
        for ln in code_lines:
            m_inh = re.match(r"^class\s+([a-zA-Z_]\w*)\s*\(\s*([a-zA-Z_]\w*)", ln)
            if m_inh:
                child_cls = m_inh.group(1).upper()
                parent_cls = m_inh.group(2).upper()
                rules_to_add.append(f"{child_cls} -> {parent_cls}")
                rules_to_add.append(f"{child_cls} -> PYTHON_CLASS")
                continue

            m_cls = re.match(r"^class\s+([a-zA-Z_]\w*)", ln)
            if m_cls:
                rules_to_add.append(f"{m_cls.group(1).upper()} -> PYTHON_CLASS")
                continue

            m_adef = re.match(r"^async\s+def\s+([a-zA-Z_]\w*)", ln)
            if m_adef:
                rules_to_add.append(f"{m_adef.group(1).upper()} -> PYTHON_ASYNC_FUNC")
                continue

            m_def = re.match(r"^def\s+([a-zA-Z_]\w*)", ln)
            if m_def:
                fn_name = m_def.group(1).upper()
                if not fn_name.startswith("__"):
                    rules_to_add.append(f"{fn_name} -> PYTHON_FUNCTION")
                continue

            m_from = re.match(r"^from\s+([a-zA-Z_][\w.]*)\s+import\s+([a-zA-Z_]\w*)", ln)
            if m_from:
                rules_to_add.append(f"{m_from.group(2).upper()} -> {m_from.group(1).upper()}")
                continue

            m_imp = re.match(r"^import\s+([a-zA-Z_][\w.]*)", ln)
            if m_imp:
                rules_to_add.append(f"{m_imp.group(1).upper()} -> PYTHON_IMPORT")
                continue

            m_dec = re.match(r"^@([a-zA-Z_][\w.]*)", ln)
            if m_dec:
                rules_to_add.append(f"{m_dec.group(1).upper()} -> PYTHON_DECORATOR")

        with self.text_reader.lock:
            self.text_reader.pending_lines.extend(rules_to_add)
        return len(rules_to_add)

    def _auto_extract_rule(self, sentence: str) -> str | None:
        pattern = (
            r"\b([A-Za-z][A-Za-z0-9_-]{2,18})\s+"
            r"(?:is a|is an|is part of|part of|uses|enables|requires|causes|produces|means|contains|creates)\s+"
            r"(?:a\s+|an\s+|the\s+)?"
            r"([A-Za-z][A-Za-z0-9_-]{2,20})\b"
        )
        m = re.search(pattern, sentence, re.IGNORECASE)
        if m:
            subj = m.group(1).upper()
            obj = m.group(2).upper()
            stop_words = {
                "THIS", "THAT", "THERE", "WHICH", "WHAT", "WHEN", "WHERE",
                "THEY", "THEM", "ALSO", "SUCH", "MOST", "SOME", "MANY",
                "USED", "INTO", "FROM", "WITH", "HAVE", "BEEN", "MORE",
            }
            if subj not in stop_words and obj not in stop_words and subj != obj:
                return f"{subj} -> {obj}"
        return None

    def _stream_sentences(
        self,
        raw_text: str,
        max_sentences: int = 50,
        pace_sec: float = 0.35,
        wiktionary_mode: bool = False,
        topic_hint: str = "",
    ) -> int:
        clean = re.sub(
            r"<(script|style|noscript|nav|footer)[^>]*>.*?</\1>",
            " ",
            raw_text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        # Wiktionary stores definitions in <ol><li>...</li></ol> lists; Wikipedia stores prose in <p>...</p>
        if wiktionary_mode:
            li_blocks = re.findall(r"<li[^>]*>(.*?)</li>", clean, flags=re.IGNORECASE | re.DOTALL)
            if li_blocks:
                clean = ". ".join(li_blocks[:35])
        else:
            p_blocks = re.findall(r"<p[^>]*>(.*?)</p>", clean, flags=re.IGNORECASE | re.DOTALL)
            if p_blocks:
                clean = " ".join(p_blocks)

        clean = re.sub(r"<[^>]+>", " ", clean)
        clean = html_lib.unescape(clean)
        clean = re.sub(r"\[[0-9]+\]", "", clean)
        clean = self._sanitize_text(clean)

        sentences = []
        for s in re.split(r"[.!?]+", clean):
            s = s.strip()
            if (
                18 <= len(s) <= 180
                and not any(tok in s for tok in ("{", "}", "=>", "|", "http", "www.", "com/", "="))
            ):
                sentences.append(s[:140])
            if len(sentences) >= max_sentences:
                break

        # If Wiktionary gave a clean first definition, synthesize a direct 'WORD -> DEFINITION_HEAD' rule
        wikt_head_rule = None
        if wiktionary_mode and topic_hint and sentences:
            head_word = re.sub(r"[^A-Za-z0-9_-]", "", topic_hint).upper()
            words_in_def = [
                w.upper() for w in re.findall(r"\b[A-Za-z]{4,16}\b", sentences[0])
                if w.upper() not in {"WITH", "FROM", "THAT", "WHICH", "INTO", "USED", "HAVING", "BEING"}
            ]
            if head_word and words_in_def:
                wikt_head_rule = f"{head_word} -> {words_in_def[0]}"

        def _feeder():
            if wikt_head_rule:
                with self.text_reader.lock:
                    self.text_reader.pending_lines.append(wikt_head_rule)
            for s in sentences:
                if self._stop.is_set():
                    break
                extracted_rule = self._auto_extract_rule(s)
                with self.text_reader.lock:
                    self.text_reader.pending_lines.append(s)
                    if extracted_rule:
                        self.text_reader.pending_lines.append(extracted_rule)
                time.sleep(pace_sec)

        threading.Thread(target=_feeder, daemon=True).start()
        return len(sentences)

    def handle_command(self, cmd_line: str) -> str | None:
        stripped = cmd_line.strip()
        upper = stripped.upper()

        if upper in ("CURIOSITY ON", "CURIOSITY"):
            self.curiosity_enabled = True
            self.last_curiosity_time = 0.0
            return "AUTONOMOUS CURIOSITY LOOP: ACTIVE (WIKIPEDIA + WIKTIONARY)"

        if upper == "CURIOSITY OFF":
            self.curiosity_enabled = False
            return "AUTONOMOUS CURIOSITY LOOP: PAUSED"

        if upper in ("RULES", "SHOW RULES", "KNOWLEDGE"):
            rules = self.text_reader.rule_graph
            print(f"\n[VPL KNOWLEDGE GRAPH — {len(rules)} LEARNED RULES]")
            for k, v in rules.items():
                print(f"  * {k} -> {v}")
            print("")
            return f"LISTED {len(rules)} RULES IN TERMINAL"

        if upper.startswith("LEARN_CODE "):
            path = os.path.expanduser(stripped[11:].strip().strip('"').strip("'"))
            if not os.path.exists(path):
                return f"PYTHON FILE NOT FOUND: {path}"
            if not path.lower().endswith(".py"):
                return "ONLY .PY FILES SUPPORTED IN PYTHON GRAMMAR MODE"
            cnt = self._extract_python_grammar(path)
            return f"EXTRACTED {cnt} PYTHON GRAMMAR RULES FROM {os.path.basename(path)}"

        if upper.startswith("READ "):
            path = os.path.expanduser(stripped[5:].strip().strip('"').strip("'"))
            if not os.path.exists(path):
                return f"FILE NOT FOUND: {path}"
            if path.lower().endswith(".pdf"):
                raw = self._extract_pdf_text(path)
                if not raw.strip():
                    return "PDF READ ERROR: INSTALL pypdf OR pdftotext"
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    raw = f.read()
            cnt = self._stream_sentences(raw, max_sentences=50, pace_sec=0.35)
            return f"STREAMING {cnt} SENTENCES FROM {os.path.basename(path)}"

        if upper.startswith("DEEP "):
            url = stripped[5:].strip()
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            self.visited_topics.add(url.split("/")[-1].upper())
            return self._fetch_url_internal(url, tag="DEEP_FORAGE", max_sentences=120, pace_sec=0.25)

        if upper.startswith("FETCH "):
            url = stripped[6:].strip()
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            self.visited_topics.add(url.split("/")[-1].upper())
            return self._fetch_url_internal(url, tag="FORAGE", max_sentences=50, pace_sec=0.35)

        return None

    def close(self):
        self._stop.set()

