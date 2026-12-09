"""One config system for every stage: a dataclass per stage (field names = the notebooks' UPPER_CASE names, same defaults),
filled from a YAML file and from `--set KEY=VALUE` command-line overrides.

YAML has no tuples: a list is turned back into a tuple when the field's default is a tuple, so the values the code sees have the
same types as in the notebooks.
"""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml


def _coerce(default: Any, value: Any) -> Any:
    if isinstance(default, tuple) and isinstance(value, list):
        if len(default) == len(value):
            return tuple(_coerce(d, v) for d, v in zip(default, value))
        return tuple(value)
    return value


def apply_values(cfg, values: dict, source: str = "config"):
    """Set fields of a config dataclass from a dict. Unknown keys are an error (a typo must not be ignored silently)."""
    names = {f.name for f in dataclasses.fields(cfg)}
    for k, v in (values or {}).items():
        if k not in names:
            raise KeyError(f"{source}: unknown setting {k!r} for {type(cfg).__name__}")
        setattr(cfg, k, _coerce(getattr(cfg, k), v))
    return cfg


def parse_overrides(items: Optional[Iterable[str]]) -> dict:
    """['KEY=VALUE', ...] -> dict; VALUE is parsed as YAML (numbers, lists, dicts, null, true/false)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set expects KEY=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_config(cls, path: Optional[str] = None, overrides: Optional[dict] = None, section: Optional[str] = None):
    """New `cls()` with the notebook defaults, then the YAML file (optionally one section of it), then the overrides."""
    cfg = cls()
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if section is not None:
            data = data.get(section) or {}
        apply_values(cfg, data, str(path))
    apply_values(cfg, overrides or {}, "--set")
    return cfg


def copy_config(cfg):
    """Per-run copy: the notebooks change some settings while they run; that happens on this copy, never on the caller's object."""
    return copy.deepcopy(cfg)


def dump_config(cfg) -> str:
    def plain(v):
        if isinstance(v, tuple):
            return [plain(x) for x in v]
        if isinstance(v, list):
            return [plain(x) for x in v]
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, Path):
            return str(v)
        return v
    return yaml.safe_dump({f.name: plain(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}, sort_keys=False, allow_unicode=True)
