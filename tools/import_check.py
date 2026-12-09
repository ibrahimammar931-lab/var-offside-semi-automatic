"""Imports every module of the package. GPU-only libraries that are not installed (torch, ultralytics, supervision, torchreid,
transformers, rtmlib, multihmr2, ...) are replaced by empty stand-in modules for this check only, so the test runs on any machine.
It catches syntax errors, missing / circular imports and module-level code that fails; it runs no pipeline code.

usage: python tools/import_check.py
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GPU_ONLY = ["torch", "torch.nn", "torch.nn.functional", "torchvision", "ultralytics", "supervision", "torchreid", "transformers",
            "rtmlib", "onnxruntime", "multihmr2", "multihmr2.api", "fast_simplification", "plotly", "plotly.graph_objects", "IPython",
            "IPython.display", "sklearn", "sklearn.cluster", "sklearn.preprocessing", "sklearn.metrics", "lap", "PIL"]


class _Anything(types.ModuleType):
    """module whose every attribute is a harmless callable object (decorators, classes, functions used at import time)"""
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name[:1].isupper():                  # class-like names (torch.Tensor, ...): a real, empty class
            cls = type(name, (), {}); setattr(self, name, cls); return cls
        return _Thing()


class _Thing:
    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]                 # used as a decorator: keep the function
        return _Thing()

    def __getattr__(self, name):
        return _Thing()


stubbed = []
missing_top = {n.split(".")[0] for n in GPU_ONLY if importlib.util.find_spec(n.split(".")[0]) is None}
for name in GPU_ONLY:
    if name.split(".")[0] in missing_top and name not in sys.modules:
        sys.modules[name] = _Anything(name); stubbed.append(name)

import offside  # noqa: E402

mods = [m.name for m in pkgutil.walk_packages(offside.__path__, "offside.") if not m.name.endswith("__main__")]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, f"{type(e).__name__}: {e}"))
print(f"imported {len(mods) - len(bad)}/{len(mods)} modules" + (f" (stand-ins for: {', '.join(sorted(set(s.split('.')[0] for s in stubbed)))})" if stubbed else ""))
for m, e in bad:
    print("   FAILED", m, "->", e)
sys.exit(1 if bad else 0)
