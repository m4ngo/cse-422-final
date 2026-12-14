"""Preprocess the Dataset/ levels for the 3D state-graph viewer.

For every level directory in Dataset/ (dump.txt + states.txt):
  * parse dump.txt into a directed graph (link source -> target = a legal move, self-loops
    dropped) and lay it out in 3D offline (layout.py)       -> viz/data/<level>.json
  * attach each state's board from states.txt: the graph gets "board" ("WxH") and "objs"
    (the distinct object lists; only apples change), each node "o" (objs index) and
    "b" (snake cells, head first)
  * analyse the four views full / pruned / condensed / pruned+condensed at the default
    slack and halo (analysis.py)                              -> viz/data/<level>.analysis.json
  * write viz/data/index.json and a cross-level summary viz/data/stats.csv

Usage:  python viz/build.py                       # everything
        python viz/build.py level_24              # only levels whose name starts with this
        python viz/build.py --repel 25 --far 0.1 level_9   # tune the layout physics
        python viz/build.py --analysis-only       # keep layouts, redo analysis
        python viz/build.py --states-only         # keep layouts + analysis, re-read states.txt

states.txt line:  <hash>|<W>x<H>|<KIND:x,y[>x,y]>;...|<x,y>;...   (snake head first, y up)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from analysis import VIEWS, analyze_level
from layout import LAYOUT, force_layout

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset"
DATA = Path(__file__).resolve().parent / "data"
STAT_KEYS = ["nodes", "edges", "lambda2_norm", "phi", "method", "h", "cut_forward", "cut_back",
             "can_win", "win_prob", "stuck_prob", "expected_moves"]


def node_type(h):
    return "start" if h.startswith("s") else "win" if h.startswith("w") else "state"


def level_key(p):
    try:
        return int(p.name.split("-")[0].split("_")[1])
    except (IndexError, ValueError):
        return 10 ** 9


def parse_edges(level_dir):
    nodes, edges = set(), set()
    for line in (level_dir / "dump.txt").read_text().splitlines():
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if parts:
            key, *succ = parts
            nodes.update(parts)
            edges.update((key, s) for s in succ if s != key)
    return sorted(nodes), sorted(edges)


def layout_params(args):
    return {k: getattr(args, k) for k in LAYOUT}


def layout_graph(level_dir, args):
    ids, edges = parse_edges(level_dir)
    ix = {h: i for i, h in enumerate(ids)}
    pos = np.round(force_layout(len(ids), [ix[a] for a, _ in edges], [ix[b] for _, b in edges],
                                **layout_params(args)), 2)
    return {"level": level_dir.name,
            "nodes": [{"id": h, "type": node_type(h), "x": float(x), "y": float(y), "z": float(z)}
                      for h, (x, y, z) in zip(ids, pos)],
            "links": [{"source": a, "target": b} for a, b in edges]}


def attach_states(graph, level_dir):
    """Add board/objs to the graph and o/b to its nodes; return hashes without a state."""
    states = {}
    for line in (level_dir / "states.txt").read_text().splitlines():
        if line.strip():
            h, board, objs, snake = line.strip().split("|")
            states[h] = (board, objs, snake)
    objs, boards, missing = {}, set(), []
    for n in graph["nodes"]:
        n.pop("o", None), n.pop("b", None)
        if n["id"] not in states:
            missing.append(n["id"])
            continue
        board, ob, snake = states[n["id"]]
        boards.add(board)
        n["o"], n["b"] = objs.setdefault(ob, len(objs)), snake
    assert len(boards) <= 1, f"{graph['level']}: several board sizes {boards}"
    graph["board"], graph["objs"] = (boards or {None}).pop(), list(objs)
    return missing


def analyse(graph, args):
    """Write data/<level>.analysis.json; return headline numbers per view."""
    ix = {n["id"]: i for i, n in enumerate(graph["nodes"])}
    t0 = time.time()
    res = analyze_level(len(ix), [ix[l["source"]] for l in graph["links"]],
                        [ix[l["target"]] for l in graph["links"]],
                        [n["type"] for n in graph["nodes"]], args.slack, args.halo)
    (DATA / f"{graph['level']}.analysis.json").write_text(json.dumps(res, separators=(",", ":")))
    return {"seconds": round(time.time() - t0, 1),
            **{v: {k: res["views"][v]["stats"][k] for k in STAT_KEYS} for v in VIEWS}}


def write_stats_csv(index):
    with open(DATA / "stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "wins"] + [f"{v}_{k}" for v in VIEWS for k in STAT_KEYS])
        for m in index:
            a = m.get("analysis") or {}
            w.writerow([m["level"], m["win"]] + [round(x, 6) if isinstance(x, float) else x
                                                 for v in VIEWS for x in (a.get(v) or {}).values()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="?", default="", help="only rebuild levels whose name starts with this")
    ap.add_argument("--link-len", type=float, default=LAYOUT["link_len"], help="spring rest length")
    ap.add_argument("--stiff", type=float, default=LAYOUT["stiff"], help="spring stiffness (divided by min endpoint degree)")
    ap.add_argument("--repel", type=float, default=LAYOUT["repel"], help="local node repulsion")
    ap.add_argument("--far", type=float, default=LAYOUT["far"], help="long-range repulsion between regions")
    ap.add_argument("--iters", type=int, default=LAYOUT["iters"], help="simulation steps (default scales with size)")
    ap.add_argument("--analysis-only", action="store_true", help="keep layouts, redo analysis")
    ap.add_argument("--states-only", action="store_true", help="keep layouts + analysis, re-read states.txt")
    ap.add_argument("--slack", type=int, default=2, help="pruned: extra moves allowed over shortest path")
    ap.add_argument("--halo", type=int, default=3, help="pruned: neighbourhood radius around those paths")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    index = []
    for d in sorted((d for d in DATASET.iterdir() if (d / "dump.txt").exists()), key=level_key):
        out = DATA / f"{d.name}.json"
        chosen = d.name.startswith(args.prefix)
        relayout = not out.exists() or chosen and not (args.analysis_only or args.states_only)
        t0 = time.time()
        g = layout_graph(d, args) if relayout else json.loads(out.read_text())
        g.pop("layout", None)
        g["links"] = [{"source": a, "target": b} for a, b in parse_edges(d)[1]]   # cheap; keeps the layout
        old = g.pop("meta", {})
        missing = attach_states(g, d)
        reanalyse = relayout or chosen and args.analysis_only or not (DATA / f"{d.name}.analysis.json").exists()
        counts = {t: sum(n["type"] == t for n in g["nodes"]) for t in ("start", "win", "state")}
        meta = {"level": d.name, "nodes": len(g["nodes"]), "edges": len(g["links"]), **counts,
                "missing_states": missing,
                "analysis": analyse(g, args) if reanalyse else old.get("analysis")}
        out.write_text(json.dumps({"meta": meta, **g}, separators=(",", ":")))
        index.append(meta)
        if relayout or reanalyse:
            print(f"{d.name:36s} nodes={meta['nodes']:5d} edges={meta['edges']:5d} win={counts['win']} "
                  f"missing_states={len(missing)} {'layout+' if relayout else ''}analysis {time.time() - t0:.1f}s")

    (DATA / "index.json").write_text(json.dumps(index, indent=1))
    write_stats_csv(index)


if __name__ == "__main__":
    main()
