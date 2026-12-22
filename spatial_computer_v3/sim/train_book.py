"""
train_book.py — Fast Offline Batch Book & Paper Trainer for VPL Spatial Computer v3
Supports .txt, .pdf, and .epub files. Ingests full books/papers into System 2
(vpl_layer2_corpus.json), extracts A -> B rules, and compiles Q8.8 REM reflexes.
"""
import argparse
import html
import json
import os
import re
import subprocess
import zipfile
from collections import Counter
from .vpl_layer2 import VPLLayer2Reasoner

STOP_WORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
    "there", "their", "what", "out", "about", "who", "get", "which", "when",
    "make", "can", "like", "time", "just", "him", "know", "take", "into",
    "your", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after",
    "use", "two", "how", "our", "work", "first", "well", "way", "even", "new",
    "want", "because", "any", "these", "give", "most", "was", "were", "been",
    "has", "had", "are", "more", "very", "such", "may", "should", "must",
}

def strip_gutenberg_boilerplate(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if end_m:
        text = text[:end_m.start()]
    return text

def extract_text_from_file(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".epub":
        chapters: list[str] = []
        with zipfile.ZipFile(filepath, "r") as zf:
            html_files = sorted(
                name for name in zf.namelist()
                if name.lower().endswith((".xhtml", ".html", ".htm"))
            )
            for name in html_files:
                raw_html = zf.read(name).decode("utf-8", errors="ignore")
                body_m = re.search(r"<body[^>]*>(.*?)</body>", raw_html, re.IGNORECASE | re.DOTALL)
                chunk = body_m.group(1) if body_m else raw_html
                chunk = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", chunk, flags=re.IGNORECASE | re.DOTALL)
                plain = html.unescape(re.sub(r"<[^>]+>", " ", chunk))
                chapters.append(plain)
        return "\n".join(chapters)

    if ext == ".pdf":
        # 1. Try pypdf / PyPDF2 if installed in Python environment
        for mod_name in ("pypdf", "PyPDF2"):
            try:
                mod = __import__(mod_name)
                reader = mod.PdfReader(filepath)
                return "\n".join((page.extract_text() or "") for page in reader.pages)
            except ImportError:
                continue
        # 2. Fall back to Linux poppler-utils pdftotext
        try:
            res = subprocess.run(
                ["pdftotext", filepath, "-"],
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout
        except FileNotFoundError as exc:
            raise RuntimeError(
                "PDF extraction requires 'pypdf' (pip install pypdf) or 'pdftotext' (sudo apt install poppler-utils)."
            ) from exc

    # Default: plain text (.txt, .md, etc.)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    if raw.lstrip()[:200].lower().startswith(("<!doctype html", "<html")):
        raise ValueError(f"'{filepath}' appears to be an HTML webpage rather than a plain-text book.")
    return strip_gutenberg_boilerplate(raw)

def main():
    parser = argparse.ArgumentParser(description="Batch-train VPL Spatial Computer v3 on a book or paper (.txt, .pdf, .epub)")
    parser.add_argument("book_path", help="Path to the .txt, .pdf, or .epub file")
    parser.add_argument("--max-sentences", type=int, default=15000, help="Max sentences to ingest (default: 15000)")
    parser.add_argument("--top-rules", type=int, default=200, help="Number of top A -> B rules to extract (default: 200)")
    args = parser.parse_args()

    if not os.path.exists(args.book_path):
        raise FileNotFoundError(f"File not found: {args.book_path}")

    sim_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_path = os.path.join(sim_dir, "vpl_layer2_corpus.json")
    rules_path = os.path.join(sim_dir, "vpl_swarm_rules.json")

    raw_text = extract_text_from_file(args.book_path)

    # Normalize whitespace & split into clean sentences
    clean_text = re.sub(r"\s+", " ", raw_text)
    raw_sentences = re.split(r"(?<=[.!?])\s+", clean_text)
    sentences = [
        s.strip() for s in raw_sentences
        if 4 <= len(s.split()) <= 45 and "http" not in s.lower() and "/" not in s
    ][: args.max_sentences]

    print(f"[VPL BOOK TRAINER] Loaded '{os.path.basename(args.book_path)}' ({len(sentences)} clean sentences)...")

    layer2 = VPLLayer2Reasoner(corpus_path=corpus_path)
    pair_counts: Counter[tuple[str, str]] = Counter()

    for idx, sent in enumerate(sentences, 1):
        layer2.ingest_sentence(sent, surprise_gain=1.0, save=False)

        words = [
            w.upper() for w in re.findall(r"[A-Za-z]{4,}", sent)
            if w.lower() not in STOP_WORDS
        ]
        unique_words = list(dict.fromkeys(words))[:6]
        for a, b in zip(unique_words, unique_words[1:]):
            if a != b:
                pair_counts[(a, b)] += 1

        if idx % 2000 == 0:
            print(f"  ...ingested {idx}/{len(sentences)} sentences | VOCAB={layer2.vocab_count}W")

    existing_rules: dict[str, str] = {}
    if os.path.exists(rules_path):
        try:
            with open(rules_path, "r", encoding="utf-8") as f:
                existing_rules = json.load(f)
        except Exception:
            pass

    added_rules = 0
    for (src, dst), count in pair_counts.most_common(args.top_rules):
        if count >= 2:
            layer2.ingest_rule(src, dst, weight=min(8.0, 1.0 + 0.25 * count))
            if src not in existing_rules:
                existing_rules[src] = dst
                added_rules += 1

    with open(rules_path, "w", encoding="utf-8") as f:
        json.dump(existing_rules, f, indent=2)

    q8_rules = layer2.rem_sleep_distill(save_dir=sim_dir)
    print(
        f"[VPL BOOK TRAINER DONE] Vocab={layer2.vocab_count} words | "
        f"Added {added_rules} new A->B rules | Compiled {len(q8_rules)} Q8.8 reflexes!"
    )

if __name__ == "__main__":
    main()
