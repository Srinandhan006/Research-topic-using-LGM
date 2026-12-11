from __future__ import annotations

import argparse
from pathlib import Path

from backend.app import CoraData


COLORS = ["#c3ef5b", "#f4a261", "#82d8cb", "#9e9cf6", "#f17e90", "#6cb9f5", "#d4a3ef"]


def quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Cora paper neighborhood to Graphviz DOT")
    parser.add_argument("--paper-id", required=True, help="Cora paper ID at the center of the graph")
    parser.add_argument("--hops", type=int, default=1, choices=(1, 2), help="Neighborhood radius")
    parser.add_argument("--out", default="cora-neighborhood.dot", help="Output DOT file")
    args = parser.parse_args()

    data = CoraData()
    data.load()
    graph = data.graph(args.paper_id, args.hops)
    topic_colors = {topic: COLORS[i % len(COLORS)] for i, topic in enumerate(data.label_names)}
    lines = [
        "graph CoraNeighborhood {",
        '  graph [overlap=false, splines=true, bgcolor="#101411", label="Cora citation neighborhood", fontcolor="#ecf0e8"];',
        '  node [style=filled, fontname="Arial", fontcolor="#101411"];',
        '  edge [color="#71806e", penwidth=1.2];',
    ]
    for node in graph["nodes"]:
        shape = "doublecircle" if node["is_center"] else ("diamond" if node["is_training_label"] else "ellipse")
        color = topic_colors[node["topic"]]
        lines.append(f"  {quote(node['id'])} [label={quote(node['id'])}, fillcolor={quote(color)}, shape={shape}];")
    for edge in graph["edges"]:
        lines.append(f"  {quote(edge['source'])} -- {quote(edge['target'])};")
    lines.append("}")
    output = Path(args.out)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(graph['nodes'])} papers and {len(graph['edges'])} citations to {output.resolve()}")


if __name__ == "__main__":
    main()
