"""Config defaults vs the notebook: executes the notebook's setting assignments (the statements the converter moved to the
config dataclass), in order, and compares every value with the dataclass default. Also lists settings the dataclass lacks and
dataclass fields the notebook does not have (deliberate additions, documented in NOTES.md).

usage: python tools/check_config.py <spec> <module:Class>
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
from nb2pkg import Converter  # noqa: E402


def main(spec_name, target):
    spec = importlib.import_module(f"specs.{spec_name}").SPEC
    conv = Converter(spec); conv.analyse()
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    ns = dict(Path=Path, np=np, torch=torch, os=__import__("os"), globals=lambda: {}, SimpleNamespace=types.SimpleNamespace)
    nb_vals = {}
    for i, st in conv.config:
        try:
            exec(compile(ast.Module(body=[st], type_ignores=[]), f"cell{i}", "exec"), ns)
        except Exception as e:
            print(f"   (cell {i} line {st.lineno}: not evaluated: {type(e).__name__}: {e})")
            continue
        for n in conv._assign_names(st):
            nb_vals[n] = ns[n]
    for k, v in list(nb_vals.items()):                    # cfg = SimpleNamespace(...): its fields are the settings
        if isinstance(v, types.SimpleNamespace):
            del nb_vals[k]; nb_vals.update(vars(v))
    mod, cls = target.split(":")
    C = getattr(importlib.import_module(mod), cls)()
    fields = {f.name for f in dataclasses.fields(C)}
    diff, missing = [], []
    for n, v in nb_vals.items():
        if n not in fields:
            missing.append(n); continue
        w = getattr(C, n)
        same = (w == v) if not isinstance(v, np.ndarray) else np.array_equal(v, w)
        if isinstance(v, (tuple, list)) and isinstance(w, (tuple, list)):
            same = list(map(lambda x: list(x) if isinstance(x, tuple) else x, v)) == list(map(lambda x: list(x) if isinstance(x, tuple) else x, w)) and type(v) == type(w)
        if not same:
            diff.append((n, v, w))
    extra = sorted(fields - set(nb_vals))
    print(f"[{spec_name}] config: {len(nb_vals)} notebook settings, {len(diff)} default(s) differ, {len(missing)} missing" + (" ✓" if not diff and not missing else ""))
    for n, v, w in diff:
        print(f"   {n}: notebook {v!r}  |  package {w!r}")
    for n in missing:
        print(f"   MISSING in the dataclass: {n}")
    print(f"   fields not set by the notebook's config cells: {extra}")
    return len(missing)


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
