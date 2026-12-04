import html as html_lib
import os
import random
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request


class VPLDesktopWebReader:
    """Feeds Clipboard text, local files (.pdf/.txt/.md), & deep Wikipedia curiosity foraging."""
    def __init__(self, text_reader, watch_clipboard: bool = True, curiosity_enabled: bool = True):
        self.text_reader = text_reader
        self.watch_clipboard = watch_clipboard
        self.curiosity_enabled = curiosity_enabled
        self.visited_topics: set[str] = set()
        self.curiosity_hops = 0
        self.max_curiosity_hops = 12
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
        """Finds a dangling concept in rule_graph (including hyphenated or multi-word terms)."""
        rules = self.text_reader.rule_graph
        known_subjects = {k.upper() for k in rules.keys()}
        ignored = {"WELCOME", "SYSTEM_OK", "REM_SLEEP", "NEUROGENESIS"}
        candidates = []

        for val in rules.values():
            word = val.split("->")[-1].strip().upper()
            is_valid_term = all(c.isalpha() or c in ("-", " ") for c in word)
            if (
                is_valid_term
                and 4 <= len(word) <= 24
                and word not in known_subjects
                and word not in self.visited_topics
                and word not in ignored
            ):
                candidates.append(word)

        return random.choice(candidates) if candidates else None

    def _fetch_url_internal(
        self,
        url: str,
        tag: str = "FORAGE",
        max_sentences: int = 50,
        pace_sec: float = 0.35,
    ) -> str:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VPL-SpatialComputer/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            cnt = self._stream_sentences(html, max_sentences=max_sentences, pace_sec=pace_sec)
            msg = f"{tag}: READ {cnt} SENTENCES FROM {url.split('/')[-1][:28]}"
            print(f"[VPL CURIOSITY/FORAGER] {msg}")
            return msg
        except Exception as e:
            return f"FETCH ERROR: {self._sanitize_text(str(e))[:40]}"

    def _background_loop(self):
        while not self._stop.is_set():
            # 1. Monitor clipboard for copied text
            if self.watch_clipboard:
                clip = self._get_clipboard_linux()
                if clip and clip != self._last_clip and len(clip) <= 600:
                    self._last_clip = clip
                    lines = [self._sanitize_text(ln) for ln in clip.splitlines() if ln.strip()][:3]
                    with self.text_reader.lock:
                        self.text_reader.pending_lines.extend([ln[:140] for ln in lines if ln])

            # 2. Autonomous Curiosity Drive: explore an unvisited concept every ~45s when queue is idle
            now = time.time()
            if (
                self.curiosity_enabled
                and self.curiosity_hops < self.max_curiosity_hops
                and (now - self.last_curiosity_time > 45.0)
                and not self.text_reader.active_token_queue
            ):
                topic = self._pick_curiosity_topic()
                if topic:
                    self.visited_topics.add(topic)
                    self.curiosity_hops += 1
                    self.last_curiosity_time = now
                    wiki_slug = urllib.parse.quote(topic.replace(" ", "_").capitalize())
                    self._fetch_url_internal(
                        f"https://wikipedia.org{wiki_slug}",
                        tag=f"CURIOUS({topic})",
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

    def _auto_extract_rule(self, sentence: str) -> str | None:
        """Extracts rich causal, structural, & functional relations into 'X -> Y' rules."""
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

    def _stream_sentences(self, raw_text: str, max_sentences: int = 50, pace_sec: float = 0.35) -> int:
        clean = re.sub(
            r"<(script|style|noscript|nav|footer)[^>]*>.*?</\1>",
            " ",
            raw_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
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
                20 <= len(s) <= 180
                and not any(tok in s for tok in ("{", "}", "=>", "|", "http", "www.", "com/", "="))
            ):
                sentences.append(s[:140])
            if len(sentences) >= max_sentences:
                break

        def _feeder():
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
            return "AUTONOMOUS CURIOSITY LOOP: ACTIVE"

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

