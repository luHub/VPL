import json
import re
from pathlib import Path


class MathDependencyGraph:
    def __init__(self, out_path: str):
        self.path = Path(out_path)
        self.macros: list[str] = []
        self.nodes: dict[str, dict] = {}

    def set_macros(self, macros: list[str]):
        self.macros = macros
        self.save()

    def add_nodes(self, new_nodes: dict[str, dict]):
        for node_id, payload in new_nodes.items():
            if isinstance(payload, dict):
                self.nodes[node_id] = {
                    "type": payload.get("type", "statement"),
                    "symbols": payload.get("symbols", []),
                    "summary": payload.get("summary", ""),
                    "depends_on": payload.get("depends_on", []),
                }
        self.save()

    def build_context_slice(self, latex_chunk: str, max_hops: int = 2) -> str:
        """Select only relevant ancestor nodes + macros within a tight token budget."""
        lines = []
        if self.macros:
            used_macros = [m for m in self.macros if any(tok in latex_chunk for tok in re.findall(r"\\[a-zA-Z]+", m))]
            if used_macros:
                lines.append("**Active Preamble Macros:** " + " ; ".join(used_macros))

        seeds = set()
        refs = re.findall(r"\\(?:eq|c|v)?ref\{([^}]+)\}", latex_chunk)
        for nid, data in self.nodes.items():
            if any(r in nid for r in refs):
                seeds.add(nid)
            if any(sym and sym in latex_chunk for sym in data.get("symbols", [])):
                seeds.add(nid)

        visited = set(seeds)
        frontier = list(seeds)
        for _ in range(max_hops):
            next_frontier = []
            for nid in frontier:
                for dep in self.nodes.get(nid, {}).get("depends_on", []):
                    if dep in self.nodes and dep not in visited:
                        visited.add(dep)
                        next_frontier.append(dep)
            frontier = next_frontier

        for nid in list(visited)[:3]:
            node = self.nodes[nid]
            deps = ", ".join(node["depends_on"]) or "None"
            syms = ", ".join(node["symbols"]) or "None"
            lines.append(
                f"- **{nid}** ({node['type']}) | *Symbols:* {syms} | *Claim:* {node['summary'][:110]} | *Deps:* {deps}"
            )

        return "\n".join(lines) if lines else "None yet (opening section)."

    def find_cycles(self) -> list[list[str]]:
        cycles = []

        def dfs(nid: str, path: list[str]):
            if nid in path:
                cycles.append(path[path.index(nid):] + [nid])
                return
            for dep in self.nodes.get(nid, {}).get("depends_on", []):
                if dep in self.nodes:
                    dfs(dep, path + [nid])

        for nid in self.nodes:
            dfs(nid, [])
        return cycles

    def save(self):
        payload = {"macros": self.macros, "nodes": self.nodes}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

