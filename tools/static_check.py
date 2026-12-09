"""Static checks of the refactor (no pipeline run):

  1. names     : every name a notebook cell defines or reads (functions, classes, globals, config fields) exists in the
                 package as a function / class / variable / attribute / config field / argument.
  2. constants : for every function defined in both the notebook and the package (same name), the numeric and string
                 constants are the same multiset; plus, per stage, the multiset of ALL numeric constants of the notebook
                 vs the package modules (differences are printed for review).
  3. defaults  : config defaults of the package dataclass == the notebook's config values (where the notebook has a CFG
                 dataclass or a cfg = SimpleNamespace(...) / UPPER_CASE = value block).

usage: python tools/static_check.py <stage>   (stage = calib2d | calib3d | ...)
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "offside"

STAGES = {
    "calib2d": dict(nb="notebooks/calibration01.ipynb",
                    pkg=["calibration/pitch.py", "calibration/ui_common.py", "calibration/calib2d"],
                    cfg_module="offside.calibration.calib2d.config", cfg_class="CFG", nb_cfg="dataclass:CFG"),
    "calib3d": dict(nb="notebooks/calibration02.ipynb",
                    pkg=["calibration/pitch.py", "calibration/ui_common.py", "calibration/calib3d"],
                    cfg_module="offside.calibration.calib3d.config", cfg_class="CFG", nb_cfg="dataclass:CFG"),
}

# names of the notebooks that are display-only / IPython-only and intentionally have no package counterpart
IGNORE = {"display", "HTML", "Video", "get_ipython", "_", "__", "In", "Out"}


def cells(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        src = "\n".join(("pass  # " + l) if l.lstrip().startswith(("%", "!")) else l for l in src.splitlines())
        out.append((i, src))
    return out


def pkg_files(stage):
    fs = []
    for p in STAGES[stage]["pkg"]:
        q = PKG / p
        fs += sorted(q.rglob("*.py")) if q.is_dir() else [q]
    return fs


def identifiers(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name): ids.add(n.id)
        elif isinstance(n, ast.Attribute): ids.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): ids.add(n.name)
        elif isinstance(n, ast.arg): ids.add(n.arg)
        elif isinstance(n, ast.keyword) and n.arg: ids.add(n.arg)
        elif isinstance(n, ast.alias): ids.add((n.asname or n.name).split(".")[0])
    return ids


def defined_and_read(tree):
    """top-level names a cell defines, and names it reads that it did not define itself"""
    defined, read = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (defined if isinstance(n.ctx, ast.Store) else read).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            defined.add(n.name)
    return defined, read


def consts(node):
    nums, strs = Counter(), Counter()
    for n in ast.walk(node):
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool) or v is None: continue
            if isinstance(v, (int, float, complex)): nums[repr(v)] += 1
            elif isinstance(v, str) and v.strip() and not v.startswith(("\n", " ")): strs[v] += 1
    return nums, strs


def funcs(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(n.name, []).append(n)
    return out


def check(stage):
    st = STAGES[stage]
    nb_cells = cells(ROOT / st["nb"])
    nb_trees = []
    for i, src in nb_cells:
        try:
            nb_trees.append((i, ast.parse(src)))
        except SyntaxError as e:
            print(f"  ! notebook cell {i} does not parse: {e}")
    pkg_trees = [(p, ast.parse(p.read_text(encoding="utf-8"))) for p in pkg_files(stage)]
    pkg_ids = set().union(*(identifiers(t) for _, t in pkg_trees))
    builtins_ = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)

    # 1. names
    missing = []
    for i, t in nb_trees:
        d, r = defined_and_read(t)
        for name in sorted((d | r) - builtins_ - IGNORE):
            if name not in pkg_ids:
                missing.append((i, name))
    print(f"[{stage}] 1. names: {len(missing)} notebook name(s) not found in the package" + (":" if missing else " ✓"))
    for i, n in missing:
        print(f"      cell {i}: {n}")

    # 2a. constants per function (same name)
    nb_f = {}
    for i, t in nb_trees:
        for k, v in funcs(t).items(): nb_f.setdefault(k, []).extend(v)
    pk_f = {}
    for p, t in pkg_trees:
        for k, v in funcs(t).items(): pk_f.setdefault(k, []).extend(v)
    diffs = []
    for name, nodes in nb_f.items():
        if name not in pk_f:
            continue
        a_n, a_s = consts(nodes[0]); b_n, b_s = consts(pk_f[name][0])
        if a_n != b_n or (a_s - b_s):
            diffs.append((name, dict(a_n - b_n), dict(b_n - a_n), dict(a_s - b_s)))
    print(f"[{stage}] 2a. constants per function: {len(diffs)} function(s) differ" + (":" if diffs else " ✓"))
    for name, only_nb, only_pkg, str_nb in diffs:
        print(f"      {name}: numbers only in notebook {only_nb} | only in package {only_pkg} | strings only in notebook {str_nb}")
    missing_f = sorted(set(nb_f) - set(pk_f))
    if missing_f:
        print(f"      notebook functions with no package function of the same name: {missing_f}")

    # 2b. all numeric constants of the stage
    a = Counter(); b = Counter()
    for _, t in nb_trees: a += consts(t)[0]
    for _, t in pkg_trees: b += consts(t)[0]
    print(f"[{stage}] 2b. numeric constants, whole stage: only in notebook {dict(a - b) or '{} ✓'} | only in package {dict(b - a) or '{}'}")

    # 3. config defaults
    kind, cname = st["nb_cfg"].split(":")
    if kind == "dataclass":
        ns = {}
        for i, src in nb_cells:
            t = ast.parse(src)
            for n in t.body:
                if isinstance(n, ast.ClassDef) and n.name == cname:
                    code = "from dataclasses import dataclass, field\nfrom typing import Optional, Dict, List\n" + ast.unparse(n)   # unparse keeps the @dataclass decorator
                    exec(code, ns)
        nb_cfg = ns[cname]()
        sys.path.insert(0, str(ROOT / "src"))
        mod = __import__(st["cfg_module"], fromlist=[st["cfg_class"]])
        pk_cfg = getattr(mod, st["cfg_class"])()
        diff = []
        for k, v in vars(nb_cfg).items():
            if not hasattr(pk_cfg, k):
                diff.append((k, v, "<missing>"))
            elif getattr(pk_cfg, k) != v:
                diff.append((k, v, getattr(pk_cfg, k)))
        extra = sorted(set(vars(pk_cfg)) - set(vars(nb_cfg)))
        print(f"[{stage}] 3. config defaults: {len(diff)} difference(s)" + (":" if diff else " ✓") + (f"  (package-only fields: {extra})" if extra else ""))
        for k, v, w in diff:
            print(f"      {k}: notebook {v!r} | package {w!r}")


if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STAGES)):
        check(s)
        print()
