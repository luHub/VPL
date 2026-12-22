import re
from pathlib import Path

C_KEYWORDS = {
    "if", "else", "for", "while", "switch", "case", "return", "sizeof",
    "typeof", "offsetof", "container_of", "likely", "unlikely", "min", "max",
    "dev_err", "dev_info", "dev_warn", "dev_dbg", "pr_err", "pr_info", "pr_debug",
    "printk", "kzalloc", "kmalloc", "kfree", "devm_kzalloc", "mutex_lock",
    "mutex_unlock", "spin_lock", "spin_unlock", "spin_lock_irqsave",
    "spin_unlock_irqrestore", "BIT", "GENMASK", "ARRAY_SIZE",
}

def _strip_c_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    return code

def _split_oversized_chunk(code: str, max_chars: int) -> list[str]:
    if len(code) <= max_chars:
        return [code]
    parts, cur = [], ""
    for line in code.splitlines():
        if len(cur) + len(line) + 1 > max_chars and cur:
            parts.append(cur.strip())
            cur = line
        else:
            cur = f"{cur}\n{line}".strip()
    if cur:
        parts.append(cur.strip())
    return parts

def scan_driver_directory(root_dir: str, max_chars: int = 1400) -> tuple[dict, dict[str, dict], list[dict]]:
    """
    Recursively scan a Linux driver directory (e.g., drivers/staging/<driver>).
    Returns (metadata_files, deterministic_graph_nodes, code_chunks).
    """
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Driver directory not found: {root}")

    meta_docs: dict[str, str] = {}
    nodes: dict[str, dict] = {}
    chunks: list[dict] = []

    all_files = sorted(root.rglob("*"))
    h_files = [f for f in all_files if f.is_file() and f.suffix == ".h"]
    c_files = [f for f in all_files if f.is_file() and f.suffix == ".c"]

    # 1. Capture Kconfig, Makefile, and TODO files for subsystem overview
    for f in all_files:
        if f.is_file() and f.name in {"Kconfig", "Makefile", "TODO", "README"}:
            rel = str(f.relative_to(root))
            meta_docs[rel] = f.read_text(encoding="utf-8", errors="replace")[:2000]

    # 2. Extract structs and register macros from headers (.h) and source (.c)
    struct_pat = re.compile(r"\bstruct\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", re.DOTALL)
    define_pat = re.compile(r"^\s*#define\s+([A-Z_][A-Z0-9_]{2,})\s+([^\n]+)", re.MULTILINE)

    for f in h_files + c_files:
        rel = str(f.relative_to(root))
        clean = _strip_c_comments(f.read_text(encoding="utf-8", errors="replace"))

        for m in struct_pat.finditer(clean):
            sname = m.group(1)
            body = re.sub(r"\s+", " ", m.group(2)).strip()
            nid = f"Struct:{sname}"
            if nid not in nodes:
                fields = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\[[^\]]*\])?\s*;", body)
                nodes[nid] = {
                    "type": "struct",
                    "file": rel,
                    "symbols": fields[:10],
                    "summary": f"struct {sname} {{ {body[:140]} }}",
                    "depends_on": [],
                }

        macros = define_pat.findall(clean)
        if macros and f.suffix == ".h":
            nid = f"Hdr:{rel}"
            macro_names = [m[0] for m in macros[:12]]
            nodes[nid] = {
                "type": "header",
                "file": rel,
                "symbols": macro_names,
                "summary": f"Header {rel} defines {len(macros)} constants ({', '.join(macro_names[:5])})",
                "depends_on": [],
            }

    # 3. Extract C functions, build call graph, and chunk code for LLM analysis
    func_sig_pat = re.compile(
        r"(?:^|\n)((?:static\s+|inline\s+|__init\s+|__exit\s+)*"
        r"(?:struct\s+[a-zA-Z_]\w*\s*\*?|[a-zA-Z_]\w*(?:\s*\*+)?)\s+"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^;{}]*\))\s*\{",
        re.MULTILINE,
    )

    known_funcs: dict[str, str] = {}
    parsed_funcs: list[dict] = []

    for f in c_files:
        rel = str(f.relative_to(root))
        raw_text = f.read_text(encoding="utf-8", errors="replace")
        clean = _strip_c_comments(raw_text)

        matches = list(func_sig_pat.finditer(clean))
        if not matches:
            for idx, sub in enumerate(_split_oversized_chunk(clean.strip(), max_chars), start=1):
                if sub:
                    chunks.append({
                        "file": rel,
                        "func": f"{Path(rel).stem}_part{idx}",
                        "code": sub,
                    })
            continue

        for i, m in enumerate(matches):
            sig = re.sub(r"\s+", " ", m.group(1)).strip()
            fname = m.group(2)
            if fname in C_KEYWORDS:
                continue
            start = m.start(1)
            end = matches[i + 1].start(1) if i + 1 < len(matches) else len(clean)
            body = clean[start:end].strip()

            nid = f"Func:{fname}"
            known_funcs[fname] = nid

            # Detect referenced structs
            used_structs = [
                f"Struct:{s}" for s in re.findall(r"\bstruct\s+([a-zA-Z_][a-zA-Z0-9_]*)", body)
                if f"Struct:{s}" in nodes
            ]

            nodes[nid] = {
                "type": "function",
                "file": rel,
                "symbols": [fname],
                "summary": sig[:160],
                "depends_on": list(dict.fromkeys(used_structs)),
            }
            parsed_funcs.append({"nid": nid, "fname": fname, "file": rel, "body": body})

            for part_idx, sub in enumerate(_split_oversized_chunk(body, max_chars), start=1):
                label = fname if part_idx == 1 else f"{fname} (part {part_idx})"
                chunks.append({"file": rel, "func": label, "code": sub})

    # Resolve function-to-function call edges
    call_pat = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
    for item in parsed_funcs:
        nid = item["nid"]
        callees = []
        for called in call_pat.findall(item["body"]):
            if called != item["fname"] and called in known_funcs:
                callees.append(known_funcs[called])
        existing = nodes[nid]["depends_on"]
        nodes[nid]["depends_on"] = list(dict.fromkeys(existing + callees))

    return meta_docs, nodes, chunks
