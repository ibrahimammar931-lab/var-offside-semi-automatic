"""Markdown table 'notebook cell -> package' for NOTES.md, generated from a conversion spec (so it cannot drift from the code).

usage: python tools/cell_map.py <spec>
"""
from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nb2pkg import Converter  # noqa: E402


def main(spec_name):
    spec = importlib.import_module(f"specs.{spec_name}").SPEC
    conv = Converter(spec); conv.analyse()
    pkg = spec["out_dir"].replace("src/", "").replace("/", ".")
    names = json.load(open(ROOT / spec["draft_dir"] / f"{spec_name}_names.json"))
    fn = {i: (m, f) for m, f, i in names["cell_funcs"]}
    print("| cell | top-level code | definitions | settings |")
    print("|---|---|---|---|")
    for i in sorted(conv.trees):
        mod, _ = spec["cells"][i]
        if mod is None:
            print(f"| {i} | — (pip installs → requirements-gpu.txt) | | |"); continue
        items = conv.top_items(i)
        defs = [st.name for k, st in items if k in ("def", "class")]
        cfgn = [n for k, st in items if k == "config" for n in conv._assign_names(st)]
        code = f"`{mod}.{fn[i][1]}(ctx)`" if i in fn else "—"
        d = f"`{mod}`: " + ", ".join(defs) if defs else ""
        c = f"{len(cfgn)} → `config.py`" if cfgn else ""
        print(f"| {i} | {code} | {d} | {c} |")


if __name__ == "__main__":
    main(sys.argv[1])
