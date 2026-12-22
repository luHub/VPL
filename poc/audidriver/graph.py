import json
import re
from pathlib import Path

class DriverDependencyGraph:
    def __init__(self, out_path: str):
        self.path = Path(out_path)
        self.meta_docs: dict[str, str] = {}
        self.nodes: dict[str, dict] = {}

    def set_metadata(self, meta_docs: dict[str, str]):
        self.meta_docs = meta_docs
        self.save()

    def add_nodes(self, new_nodes: dict[str, dict]):
        for nid, data in new_nodes.items():
            self.nodes[nid] = data
        self.save()

    def build_context_slice(self, code_chunk: str, max_items: int = 3) -> str:
        matched = []
        used_structs = set(re.findall(r"\bstruct\s+([a-zA-Z_][a-zA-Z0-9_]*)", code_chunk))
        called_funcs = set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", code_chunk))

        for s in used_structs:
            nid = f"Struct:{s}"
            if nid in self.nodes:
                matched.append(nid)

        for fn in called_funcs:
            nid = f"Func:{fn}"
            if nid in self.nodes and nid not in matched:
                matched.append(nid)

        if not matched:
            return "No prior struct or helper dependencies matched."

        return "\n".join(
            f"- {nid} ({self.nodes[nid]['file']}): {self.nodes[nid]['summary'][:110]}"
            for nid in matched[:max_items]
        )

    def find_cycles(self) -> list[list[str]]:
        cycles = []

        def dfs(nid: str, path: list[str]):
            if len(cycles) >= 25:
                return
            if nid in path:
                cycles.append(path[path.index(nid):] + [nid])
                return
            for dep in self.nodes.get(nid, {}).get("depends_on", []):
                if dep in self.nodes and dep.startswith("Func:"):
                    dfs(dep, path + [nid])

        for nid in self.nodes:
            if nid.startswith("Func:"):
                dfs(nid, [])
        return cycles

    def save(self):
        payload = {"meta_docs": list(self.meta_docs.keys()), "nodes": self.nodes}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
