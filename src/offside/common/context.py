"""Run state of one stage: what the notebook kept as module globals.

`ctx.NAME` returns the value a notebook cell assigned to NAME (set as an attribute of the context while the stage runs), or,
if no cell assigned it, the setting NAME of the stage's config dataclass. This mirrors the notebook, where settings and
computed values were globals of the same namespace, and a later cell could reassign a setting.

`ctx.globals()` stands in for the notebook's `globals()` (a few cells read optional names with `globals().get(...)` /
`"NAME" in globals()` or drop large objects with `globals().pop(...)`).
"""
from __future__ import annotations

import dataclasses


class _NbDefault:
    """Default-argument marker: the notebook's default was a global (bound when the cell ran); the function reads it from ctx."""
    __slots__ = ()

    def __repr__(self):
        return "NB_DEFAULT"


NB_DEFAULT = _NbDefault()


class StageContext:
    # config fields whose value None means "not defined" for globals() lookups (names that came from another part of a notebook)
    ABSENT_IF_NONE: frozenset = frozenset()

    def __init__(self, cfg):
        object.__setattr__(self, "cfg", cfg)
        object.__setattr__(self, "_cfg_fields", frozenset(f.name for f in dataclasses.fields(cfg)))

    def __getattr__(self, name):
        d = object.__getattribute__(self, "__dict__")
        fields = d.get("_cfg_fields", ())
        if name in fields:
            return getattr(d["cfg"], name)
        raise AttributeError(f"{name!r} is not set yet (the notebook cell that defines it has not run) and is not a setting")

    def globals(self):
        return GlobalsView(self)

    def has(self, name):
        return name in self.globals()


class GlobalsView:
    def __init__(self, ctx: StageContext):
        self._ctx = ctx

    def _lookup(self, name):
        d = object.__getattribute__(self._ctx, "__dict__")
        if name in d and name not in ("cfg", "_cfg_fields"):
            return True, d[name]
        if name in d["_cfg_fields"]:
            v = getattr(d["cfg"], name)
            if v is None and name in type(self._ctx).ABSENT_IF_NONE:
                return False, None
            return True, v
        return False, None

    def __contains__(self, name):
        return self._lookup(name)[0]

    def __getitem__(self, name):
        ok, v = self._lookup(name)
        if not ok:
            raise KeyError(name)
        return v

    def get(self, name, default=None):
        ok, v = self._lookup(name)
        return v if ok else default

    def items(self):
        d = object.__getattribute__(self._ctx, "__dict__")
        out = {}
        for k in d["_cfg_fields"]:
            ok, v = self._lookup(k)
            if ok:
                out[k] = v
        out.update({k: v for k, v in d.items() if k not in ("cfg", "_cfg_fields")})
        return out.items()

    def __setitem__(self, name, value):
        """globals()[name] = value -> ctx.name = value (the 3D notebook swaps cal5 / cal6 / img5 / img6 / H / W this way)"""
        setattr(self._ctx, name, value)

    def update(self, values=(), **kw):
        for k, v in dict(values, **kw).items():
            self[k] = v

    def pop(self, name, *default):
        d = object.__getattribute__(self._ctx, "__dict__")
        if name in d and name not in ("cfg", "_cfg_fields"):
            return d.pop(name)
        if default:
            return default[0]
        raise KeyError(name)
