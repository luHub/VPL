import re
from pathlib import Path

def extract_preamble_macros(tex_text: str) -> list[str]:
    preamble_match = re.search(r"^(.*?)\\begin\{document\}", tex_text, flags=re.DOTALL)
    if not preamble_match:
        return []
    preamble = re.sub(r"(?<!\\)%.*", "", preamble_match.group(1))
    macros = re.findall(
        r"(\\(?:re)?newcommand\*?\{[^}]+\}(?:\[\d+\])?\{[^\n]+\}|"
        r"\\DeclareMathOperator\*?\{[^}]+\}\{[^\n]+\})",
        preamble,
    )
    return [m.strip() for m in macros]

def build_deterministic_graph(body: str) -> dict[str, dict]:
    """Extract formal environments, subsections, and display equations + \\ref edges."""
    nodes: dict[str, dict] = {}
    label_to_id: dict[str, str] = {}

    # 1. Index sections/subsections that introduce mathematical concepts
    sec_pattern = re.compile(r"\\((?:sub)*section)\*?\{([^}]+)\}(.*?)(?=\\(?:sub)*section\*?\{|\Z)", flags=re.DOTALL)
    for idx, m in enumerate(sec_pattern.finditer(body), start=1):
        sec_title = re.sub(r"\s+", " ", m.group(2)).strip()
        sec_body = m.group(3)
        math_tokens = re.findall(r"\$([^$]{1,30})\$", sec_title + " " + sec_body)
        if not math_tokens and not re.search(r"(\\\[|\\begin\{(?:equation|align))", sec_body):
            continue
        lbl_m = re.search(r"\\label\{([^}]+)\}", sec_body)
        node_id = f"Sec:{lbl_m.group(1)}" if lbl_m else f"Sec:{idx}_{re.sub(r'[^a-zA-Z0-9]+', '_', sec_title)[:28]}"
        if lbl_m:
            label_to_id[lbl_m.group(1)] = node_id

        symbols = list(dict.fromkeys(s.strip() for s in math_tokens if s.strip()))[:8]
        clean_text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", sec_body)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        raw_refs = re.findall(r"\\(?:eq|c|v)?ref\{([^}]+)\}", sec_body)

        nodes[node_id] = {
            "type": m.group(1),
            "symbols": symbols,
            "summary": f"{sec_title}: {clean_text[:160]}",
            "depends_on": raw_refs,
        }

    # 2. Index display equations & formal theorem/definition blocks
    eq_pattern = re.compile(
        r"(\\begin\{(equation|align|theorem|lemma|proposition|definition)\*?\}.*?\\end\{\2\*?\}|\\\[.*?\\\])",
        flags=re.DOTALL,
    )
    for idx, m in enumerate(eq_pattern.finditer(body), start=1):
        block = m.group(1)
        env_type = m.group(2) or "equation"
        lbl_m = re.search(r"\\label\{([^}]+)\}", block)
        node_id = f"{env_type[:3].capitalize()}:{lbl_m.group(1)}" if lbl_m else f"Eq:{idx}"
        if lbl_m:
            label_to_id[lbl_m.group(1)] = node_id

        clean_eq = re.sub(r"\\label\{[^}]+\}", "", block)
        clean_eq = re.sub(r"\s+", " ", clean_eq).strip()
        symbols = list(dict.fromkeys(re.findall(r"\b[A-Za-z](?:_\{?[A-Za-z0-9+]+\}?)?", re.sub(r"\\[a-zA-Z]+", " ", clean_eq))))[:8]
        raw_refs = re.findall(r"\\(?:eq|c|v)?ref\{([^}]+)\}", block)

        nodes[node_id] = {
            "type": env_type,
            "symbols": symbols,
            "summary": clean_eq[:180],
            "depends_on": raw_refs,
        }

    # Resolve \ref links to node IDs
    for nid, data in nodes.items():
        resolved = []
        for ref in data["depends_on"]:
            target = label_to_id.get(ref, ref)
            if target in nodes and target != nid:
                resolved.append(target)
        data["depends_on"] = list(dict.fromkeys(resolved))

    return nodes

def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    sub_parts, cur = [], ""
    for para in re.split(r"\n\s*\n", block):
        if len(para) > max_chars:
            for line in para.splitlines():
                if len(cur) + len(line) + 1 > max_chars and cur:
                    sub_parts.append(cur.strip())
                    cur = line
                else:
                    cur = f"{cur}\n{line}".strip()
        elif len(cur) + len(para) + 2 > max_chars and cur:
            sub_parts.append(cur.strip())
            cur = para
        else:
            cur = f"{cur}\n\n{para}".strip()
    if cur:
        sub_parts.append(cur.strip())
    return sub_parts

def parse_tex_document(tex_path: str, max_chars: int = 1400) -> tuple[list[str], dict[str, dict], list[dict]]:
    raw = Path(tex_path).read_text(encoding="utf-8")
    macros = extract_preamble_macros(raw)

    no_comments = re.sub(r"(?<!\\)%.*", "", raw)
    body_match = re.search(
        r"\\begin\{document\}(.*?)\\end\{document\}", no_comments, flags=re.DOTALL
    )
    body = body_match.group(1).strip() if body_match else no_comments.strip()
    det_nodes = build_deterministic_graph(body)

    split_pattern = (
        r"(?=\\(?:sub)*section\*?\{|"
        r"\\begin\{(?:theorem|lemma|proposition|corollary|definition|proof|remark|assumption)\})"
    )
    raw_blocks = []
    for b in re.split(split_pattern, body):
        if b.strip():
            raw_blocks.extend(_split_oversized_block(b.strip(), max_chars))

    chunks, current, last_title = [], "", "Body excerpt"
    for block in raw_blocks:
        title = _extract_title(block) or last_title
        if _extract_title(block):
            last_title = title
        if len(current) + len(block) > max_chars and current:
            chunks.append({"title": last_title, "tex": current.strip()})
            current = block
        else:
            current = f"{current}\n\n{block}".strip()

    if current:
        chunks.append({"title": last_title, "tex": current.strip()})

    math_chunks = [
        c for c in chunks
        if re.search(r"(\$|\\\[|\\begin\{(?:equation|align|theorem|lemma|definition|proof|proposition))", c["tex"])
    ]
    return macros, det_nodes, math_chunks

def _extract_title(block: str) -> str:
    sec = re.search(r"\\(?:sub)*section\*?\{([^}]+)\}", block)
    if sec:
        return sec.group(1).strip()
    env = re.search(r"\\begin\{(theorem|lemma|proposition|definition|proof)\}", block)
    if env:
        return f"{env.group(1).capitalize()} block"
    return ""
