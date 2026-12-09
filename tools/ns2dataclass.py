"""Draft a config dataclass from a notebook's `cfg = SimpleNamespace(KEY=value,  # comment ...)` cell: same order, values and
comments (section comment lines kept). Mutable values get default_factory. The draft is then reviewed (Kaggle-dependent defaults).

usage: python tools/ns2dataclass.py <notebook> <cell> <ClassName>
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nb2pkg import load_cells  # noqa: E402


def main(nb, cell, cls):
    src = load_cells(ROOT / nb)[int(cell)]
    lines = src.splitlines()
    tree = ast.parse(src)
    call = next(n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                and getattr(n.value.func, "id", "") == "SimpleNamespace")
    out = [f"@dataclass\nclass {cls}:"]
    prev_end = call.lineno
    for kw in call.keywords:
        v = kw.value
        for ln in range(prev_end + 1, kw.value.lineno):          # comment-only lines between keywords (section headers)
            s = lines[ln - 1].strip()
            if s.startswith("#") and not lines[ln - 1].lstrip().startswith(kw.arg):
                out.append("    " + s)
        seg = ast.get_source_segment(src, v)
        last = lines[v.end_lineno - 1]
        tail = last.encode("utf-8")[v.end_col_offset:].decode("utf-8", errors="replace")
        com = tail.split("#", 1)[1].strip() if "#" in tail else ""
        mutable = isinstance(v, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp)) or (isinstance(v, ast.Call) and getattr(v.func, "id", "") in ("dict", "list", "set"))
        seg1 = " ".join(x.strip() for x in seg.splitlines()) if "\n" in seg else seg
        val = f"field(default_factory=lambda: {seg1})" if mutable else seg1
        out.append(f"    {kw.arg}: Any = {val}" + (f"    # {com}" if com else ""))
        prev_end = v.end_lineno
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
