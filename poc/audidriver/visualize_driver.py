import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

def build_driver_tree(nodes: dict[str, dict]) -> str:
    children: dict[str, list[str]] = defaultdict(list)
    in_degree = Counter()
    by_file: dict[str, list[str]] = defaultdict(list)

    for nid, data in nodes.items():
        by_file[data.get("file", "unknown")].append(nid)
        for dep in data.get("depends_on", []):
            if dep in nodes:
                children[dep].append(nid)
                in_degree[nid] += 1

    lines = [
        "====================================================================",
        " AUDIDRIVER SUBSYSTEM CALL & STRUCT TREE (Vim-Ready)",
        "====================================================================",
        f"Total Indexed Nodes: {len(nodes)} across {len(by_file)} files\n",
        "--- DIRECTORY & FILE BREAKDOWN ---",
    ]

    for fpath in sorted(by_file):
        items = by_file[fpath]
        structs = [i.split(":", 1)[1] for i in items if i.startswith("Struct:")]
        funcs = [i.split(":", 1)[1] for i in items if i.startswith("Func:")]
        lines.append(f"  {fpath} ({len(structs)} structs, {len(funcs)} funcs)")
        if structs:
            lines.append(f"    structs: {', '.join(structs[:8])}")
        if funcs:
            lines.append(f"    funcs  : {', '.join(funcs[:10])}{' ...' if len(funcs) > 10 else ''}")

    lines.append("\n--- STRUCT USAGE & FUNCTION CALL HIERARCHY ---")

    def render(nid: str, prefix: str, is_last: bool, seen: set[str]):
        conn = "└── " if is_last else "├── "
        data = nodes[nid]
        lines.append(f"{prefix}{conn}{nid} ({data.get('file', '')})")
        if nid in seen or len(seen) >= 3:
            return
        kids = children.get(nid, [])
        nxt = prefix + ("    " if is_last else "│   ")
        for i, kid in enumerate(kids):
            render(kid, nxt, i == len(kids) - 1, seen | {nid})

    roots = [nid for nid in nodes if in_degree[nid] == 0 and children.get(nid)]
    for r in roots[:40]:
        lines.append(f"[ROOT] {r} :: {nodes[r].get('summary', '')[:64]}")
        kids = children.get(r, [])
        for i, kid in enumerate(kids):
            render(kid, "", i == len(kids) - 1, {r})
        lines.append("")

    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser(description="Render AudiDriver *_graph.json as a Vim-friendly ASCII tree")
    ap.add_argument("graph_json", help="Path to *_graph.json")
    ap.add_argument("--out-dir", default="./audidriver_out")
    args = ap.parse_args()

    payload = json.loads(Path(args.graph_json).read_text(encoding="utf-8"))
    nodes = payload.get("nodes", {})
    tree = build_driver_tree(nodes)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(args.graph_json).stem}_tree.txt"
    out_path.write_text(tree + "\n", encoding="utf-8")

    print(tree)
    print(f"\n[AudiDriver Viz] Saved Vim-ready tree to: {out_path}")

if __name__ == "__main__":
    main()
