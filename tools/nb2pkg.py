"""Mechanical notebook -> package conversion (used for the large notebooks; the output is then reviewed and edited).

What it does, and nothing else:
  * scope analysis of every name (module / function / class / comprehension scopes, `global` declarations);
  * a module-level name of the notebook (setting or value computed by a cell) becomes `ctx.NAME` wherever it is used;
  * every top-level def / class goes to module level; a function that needs ctx gets `ctx` as first parameter and every call
    passes it (`f(ctx, ...)`; a function used as a value becomes `functools.partial(f, ctx)`); a class that needs ctx receives
    it in `__init__` and its methods use `self.ctx`;
  * a default argument that read a global (bound when the cell ran) becomes `NB_DEFAULT` and is resolved from ctx at the
    start of the function;
  * the top-level statements of a cell become the body of one function `<name>(ctx)`; comments are kept;
  * `globals()` -> `ctx.globals()`; `global X` declarations -> `pass` (X is then ctx.X);
  * assignments of settings in the config cells are dropped (they are the config dataclass), and listed in a draft.

usage: python tools/nb2pkg.py <spec module in tools/specs> [--write]
"""
from __future__ import annotations

import ast
import builtins
import importlib
import io
import json
import re
import sys
import tokenize
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "display", "get_ipython"}


# ───────────────────────────── notebook ─────────────────────────────

def load_cells(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    out = {}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines = []
        for l in src.splitlines():
            s = l.lstrip()
            if s.startswith(("%", "!")):
                lines.append(l[: len(l) - len(s)] + "pass  # notebook: " + s)
            else:
                lines.append(l)
        out[i] = "\n".join(lines) + "\n"
    return out


# ───────────────────────────── scopes ─────────────────────────────

class Scope:
    def __init__(self, kind, node, parent):
        self.kind, self.node, self.parent = kind, node, parent
        self.bound, self.globals, self.nonlocals = set(), set(), set()


class ScopeBuilder(ast.NodeVisitor):
    """Records, for every Name node, the scope it appears in; for every scope, the names it binds."""

    def __init__(self, cell):
        self.cell = cell
        self.scope = Scope("module", None, None)
        self.name_scope = {}            # id(Name node) -> Scope
        self.scope_of_node = {}         # id(def/class/lambda/comp node) -> its own Scope
        self.nodes = []

    def _bind(self, name, scope=None):
        (scope or self.scope).bound.add(name)

    def visit_Name(self, node):
        self.name_scope[id(node)] = self.scope
        self.nodes.append(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id)

    def visit_NamedExpr(self, node):
        s = self.scope
        while s.kind == "comp":
            s = s.parent
        self.visit(node.value)
        self.name_scope[id(node.target)] = self.scope
        self.nodes.append(node.target)
        s.bound.add(node.target.id)

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def visit_Import(self, node):
        for a in node.names:
            self._bind((a.asname or a.name).split(".")[0])

    def visit_ImportFrom(self, node):
        for a in node.names:
            self._bind(a.asname or a.name)

    def visit_ExceptHandler(self, node):
        if node.name:
            self._bind(node.name)
        self.generic_visit(node)

    def _function(self, node, is_lambda=False):
        for d in getattr(node, "decorator_list", []):
            self.visit(d)
        a = node.args
        for d in a.defaults + [d for d in a.kw_defaults if d is not None]:
            self.visit(d)
        if not is_lambda:
            for x in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
                if x.annotation is not None:
                    self.visit(x.annotation)
            if node.returns is not None:
                self.visit(node.returns)
            self._bind(node.name)
        s = Scope("function", node, self.scope)
        self.scope_of_node[id(node)] = s
        for x in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
            s.bound.add(x.arg)
        prev, self.scope = self.scope, s
        for b in (node.body if not is_lambda else [node.body]):
            self.visit(b)
        self.scope = prev

    def visit_FunctionDef(self, node):
        self._function(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._function(node, is_lambda=True)

    def visit_ClassDef(self, node):
        for d in node.decorator_list + node.bases + [k.value for k in node.keywords]:
            self.visit(d)
        self._bind(node.name)
        s = Scope("class", node, self.scope)
        self.scope_of_node[id(node)] = s
        prev, self.scope = self.scope, s
        for b in node.body:
            self.visit(b)
        self.scope = prev

    def _comp(self, node, elts):
        self.visit(node.generators[0].iter)
        s = Scope("comp", node, self.scope)
        self.scope_of_node[id(node)] = s
        prev, self.scope = self.scope, s
        for k, g in enumerate(node.generators):
            if k > 0:
                self.visit(g.iter)
            self.visit(g.target)
            for c in g.ifs:
                self.visit(c)
        for e in elts:
            self.visit(e)
        self.scope = prev

    def visit_ListComp(self, node): self._comp(node, [node.elt])
    def visit_SetComp(self, node): self._comp(node, [node.elt])
    def visit_GeneratorExp(self, node): self._comp(node, [node.elt])
    def visit_DictComp(self, node): self._comp(node, [node.key, node.value])


def resolve(name, scope):
    """'global' | 'local' | 'free' | 'class'"""
    s = scope
    if s.kind == "module":
        return "global"
    if name in s.globals:
        return "global"
    if name in s.bound and name not in s.nonlocals:
        return "class" if s.kind == "class" else "local"
    p = s.parent
    while p is not None:
        if p.kind == "module":
            return "global"
        if p.kind == "class":
            p = p.parent
            continue
        if name in p.globals:
            return "global"
        if name in p.bound:
            return "free"
        p = p.parent
    return "global"


# ───────────────────────────── text positions ─────────────────────────────

class Text:
    def __init__(self, src):
        self.src = src
        self.lines = src.splitlines(keepends=True)
        self.starts = [0]
        for l in self.lines:
            self.starts.append(self.starts[-1] + len(l))

    def off(self, lineno, col_bytes):
        line = self.lines[lineno - 1] if lineno - 1 < len(self.lines) else ""
        return self.starts[lineno - 1] + len(line.encode("utf-8")[:col_bytes].decode("utf-8", errors="replace"))

    def node_span(self, n):
        return self.off(n.lineno, n.col_offset), self.off(n.end_lineno, n.end_col_offset)

    def multiline_string_lines(self):
        """line numbers (1-based) that are continuation lines of a multi-line string literal: never re-indented"""
        inside = set()
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(self.src).readline))
        except (tokenize.TokenError, IndentationError):
            return inside
        fstart = []
        for t in toks:
            name = tokenize.tok_name[t.type]
            if name == "STRING" and t.end[0] > t.start[0]:
                inside.update(range(t.start[0] + 1, t.end[0] + 1))
            elif name == "FSTRING_START":
                fstart.append(t.start[0])
            elif name == "FSTRING_END" and fstart:
                a = fstart.pop()
                if t.end[0] > a:
                    inside.update(range(a + 1, t.end[0] + 1))
        return inside


def apply_edits(text, edits, lo=0, hi=None):
    """edits: list of (start, end, replacement) in absolute offsets; only those inside [lo, hi) are applied; returns text[lo:hi] edited"""
    hi = len(text) if hi is None else hi
    sel = sorted([e for e in edits if lo <= e[0] and e[1] <= hi], key=lambda e: (e[0], e[1]))
    out, pos = [], lo
    for s, e, r in sel:
        if s < pos:
            raise ValueError(f"overlapping edits at {s}: {text[s:e]!r}")
        out.append(text[pos:s]); out.append(r); pos = e
    out.append(text[pos:hi])
    return "".join(out)


# ───────────────────────────── conversion ─────────────────────────────

class Converter:
    def __init__(self, spec):
        self.spec = spec
        self.cells = {i: s for i, s in load_cells(ROOT / spec["notebook"]).items() if i in spec["cells"]}
        self.trees = {i: ast.parse(s) for i, s in self.cells.items()}
        self.texts = {i: Text(s) for i, s in self.cells.items()}
        self.sb = {}
        for i, t in self.trees.items():
            b = ScopeBuilder(i); b.visit(t); self.sb[i] = b
        self.report = defaultdict(list)

    # ---- classification of the top-level statements
    def top_items(self, i):
        """[(kind, stmt)] kind: import | def | class | config | code"""
        out = []
        for st in self.trees[i].body:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                out.append(("import", st))
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(("def", st))
            elif isinstance(st, ast.ClassDef):
                out.append(("class", st))
            elif i in self.spec.get("config_cells", ()) and self._is_config_assign(st):
                out.append(("config", st))
            else:
                out.append(("code", st))
        return out

    def _assign_names(self, st):
        if isinstance(st, ast.Assign):
            names = []
            for t in st.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
                elif isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
                    names += [e.id for e in t.elts]
                else:
                    return None
            return names
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            return [st.target.id]
        return None

    def _is_config_assign(self, st):
        names = self._assign_names(st)
        return bool(names) and all(n not in self.spec.get("config_exclude", ()) for n in names)

    # ---- analysis
    def analyse(self):
        spec = self.spec
        self.defs = {}            # module-level def/class name -> (cell, node)
        self.imports = {}         # alias -> import statement source
        self.config = []          # (cell, stmt)
        for i in sorted(self.trees):
            for kind, st in self.top_items(i):
                if kind in ("def", "class"):
                    if st.name in self.defs:
                        self.report["redefined"].append(f"{st.name}: cell {self.defs[st.name][0]} and cell {i} (the later one is kept, as in the notebook)")
                    self.defs[st.name] = (i, st)
                elif kind == "import":
                    seg = ast.get_source_segment(self.cells[i], st)
                    for a in st.names:
                        alias = (a.asname or a.name).split(".")[0]
                        if isinstance(st, ast.Import):
                            self.imports[alias] = f"import {a.name}" + (f" as {a.asname}" if a.asname else "")
                        else:
                            self.imports[alias] = f"from {'.' * st.level}{st.module or ''} import {a.name}" + (f" as {a.asname}" if a.asname else "")
                elif kind == "config":
                    self.config.append((i, st))
        self.config_names = set()
        for i, st in self.config:
            self.config_names.update(self._assign_names(st))
        self.config_names |= set(spec.get("extra_config_names", ()))

        self.aug_targets = {id(n.target) for t in self.trees.values() for n in ast.walk(t) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}
        # every Name occurrence that resolves to a module global
        self.occ = []             # (cell, Name node, resolution, top stmt, hoisted owner or None)
        for i, t in self.trees.items():
            b = self.sb[i]
            for st in t.body:
                owner = st if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and id(n) in b.name_scope:
                        r = resolve(n.id, b.name_scope[id(n)])
                        if r == "global":
                            self.occ.append((i, n, st, owner))

        # top-level-bound plain names (not defs / classes / imports)
        top_bound = defaultdict(set)
        for i, t in self.trees.items():
            for n in self.sb[i].scope.bound:
                top_bound[n].add(i)
        plain = {n for n in top_bound if n not in self.defs and n not in self.imports}

        shared = set(self.config_names) | set(spec.get("force_shared", ()))
        first_use = {}
        for i, n, st, owner in sorted(self.occ, key=lambda o: (o[0], o[1].lineno, o[1].col_offset)):
            if n.id not in plain:
                continue
            if owner is not None:
                shared.add(n.id)                       # read / written inside a module-level def or class
            elif i not in top_bound[n.id]:
                shared.add(n.id)                       # read in a cell that never assigns it
            else:
                k = (i, n.id)
                if k not in first_use:
                    first_use[k] = n
                    reads = isinstance(n.ctx, ast.Load) or id(n) in self.aug_targets
                    if reads and not self._assigned_before_in_cell(i, n):
                        shared.add(n.id)
        # a name bound in several cells and read in a cell where no UNCONDITIONAL top-level assignment precedes the read
        # (e.g. assigned only inside an `if`): the notebook falls back to the other cell's value -> it must be shared
        self.conditional_shared = set()
        for i, n, st, owner in self.occ:
            if owner is not None or n.id not in plain or n.id in shared or len(top_bound[n.id]) < 2:
                continue
            if not (isinstance(n.ctx, ast.Load) or id(n) in self.aug_targets):
                continue
            if not self._covered(i, n.id, n):
                shared.add(n.id); self.conditional_shared.add(n.id)
        if self.conditional_shared:
            self.report["shared because assigned only conditionally before a read"] = sorted(self.conditional_shared)
        self.G = shared - set(spec.get("force_local", ()))

        # unresolved names
        known = self.G | set(self.defs) | set(self.imports) | BUILTINS | plain
        for i, n, st, owner in self.occ:
            if n.id not in known:
                self.report["unresolved"].append(f"cell {i} line {n.lineno}: {n.id}")

        # which module-level defs / classes need ctx (fixed point)
        need = set(spec.get("force_need", ()))      # functions that must take ctx because a deliberate edit makes them read a setting
        changed = True
        while changed:
            changed = False
            for name, (i, node) in self.defs.items():
                if name in need:
                    continue
                if self._uses(i, node, need):
                    need.add(name); changed = True
        self.need = need

    def _bindings(self, i):
        """(name, (line, col)) of every module-scope binding made by the cell's top-level code: assignments, for / with targets,
        `except ... as`, imports and defs inside blocks"""
        if not hasattr(self, "_bind_cache"):
            self._bind_cache = {}
        if i not in self._bind_cache:
            out = []
            b = self.sb[i]
            for st in self.trees[i].body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                    continue
                for m in ast.walk(st):
                    if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store) and id(m) in b.name_scope and b.name_scope[id(m)].kind == "module":
                        out.append((m.id, (m.lineno, m.col_offset)))
                    elif isinstance(m, ast.ExceptHandler) and m.name and self._module_level(i, m):
                        out.append((m.name, (m.lineno, m.col_offset)))
                    elif isinstance(m, (ast.Import, ast.ImportFrom)) and self._module_level(i, m):
                        for a in m.names:
                            out.append(((a.asname or a.name).split(".")[0], (m.lineno, m.col_offset)))
                    elif isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and self._module_level(i, m):
                        out.append((m.name, (m.lineno, m.col_offset)))
            self._bind_cache[i] = out
        return self._bind_cache[i]

    def _parent_map(self, i):
        if not hasattr(self, "_pm"):
            self._pm = {}
        if i not in self._pm:
            par = {}
            for m in ast.walk(self.trees[i]):
                for ch in ast.iter_child_nodes(m):
                    par[id(ch)] = m
            self._pm[i] = par
        return self._pm[i]

    def _covering_block(self, i, m):
        """(statement list, index) after which binding `m` is certainly in effect: the rest of the block holding the binding
        statement; for a `for` target / `except ... as` name, the body of that loop / handler"""
        par = self._parent_map(i)
        child, x = m, par.get(id(m))
        while x is not None:
            if isinstance(x, (ast.For, ast.AsyncFor)) and child is x.target:
                return x.body, 0
            if isinstance(x, ast.ExceptHandler):
                return x.body, 0
            for field in ("body", "orelse", "finalbody"):
                lst = getattr(x, field, None)
                if isinstance(lst, list) and any(s is child for s in lst):
                    k = next(j for j, s in enumerate(lst) if s is child)
                    return lst, k
            child, x = x, par.get(id(x))
        return None, None

    @staticmethod
    def _def_binds(st, name):
        """True if statement `st` certainly binds `name` when it completes (all branches)"""
        D = Converter._def_binds
        lst = lambda L: any(D(s, name) for s in L)
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tg = st.targets if isinstance(st, ast.Assign) else [st.target]
            return any(isinstance(m, ast.Name) and m.id == name for t in tg for m in ast.walk(t))
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            return any((a.asname or a.name).split(".")[0] == name for a in st.names)
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return st.name == name
        if isinstance(st, ast.With):
            return lst(st.body) or any(x.optional_vars is not None and any(isinstance(m, ast.Name) and m.id == name for m in ast.walk(x.optional_vars)) for x in st.items)
        if isinstance(st, ast.If):
            return lst(st.body) and lst(st.orelse)
        if isinstance(st, ast.Try):                    # a handler that ends in continue / break / return / raise never falls through
            ends = lambda L: bool(L) and isinstance(L[-1], (ast.Continue, ast.Break, ast.Return, ast.Raise))
            return (lst(st.body) and all(lst(h.body) or ends(h.body) for h in st.handlers)) or lst(st.finalbody)
        return False

    def _covered(self, i, name, read):
        """True if some binding of `name` in cell i certainly happened before `read` (same block or an enclosing one)"""
        par = self._parent_map(i)
        # (a) a statement before the read, in the read's block or an enclosing block, certainly binds the name
        child, x = read, par.get(id(read))
        while x is not None:
            for field in ("body", "orelse", "finalbody"):
                L = getattr(x, field, None)
                if isinstance(L, list):
                    k = next((j for j, s in enumerate(L) if s is child), None)
                    if k is not None and any(self._def_binds(s, name) for s in L[:k]):
                        return True
            child, x = x, par.get(id(x))
        # (b) for targets / except names / plain bindings whose block contains the read
        anc = set()
        x = read
        while x is not None:
            anc.add(id(x)); x = par.get(id(x))
        pos = (read.lineno, read.col_offset)
        b = self.sb[i]
        for m in ast.walk(self.trees[i]):
            bound = (isinstance(m, ast.Name) and m.id == name and isinstance(m.ctx, ast.Store) and id(m) in b.name_scope
                     and b.name_scope[id(m)].kind == "module")
            bound = bound or (isinstance(m, ast.ExceptHandler) and m.name == name)
            bound = bound or (isinstance(m, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name).split(".")[0] == name for a in m.names))
            if not bound or (m.lineno, m.col_offset) >= pos:
                continue
            lst, k = self._covering_block(i, m)
            if lst is None:
                continue
            if any(id(s) in anc for s in lst[k:]):
                return True
        return False

    def _module_level(self, i, node):
        """True if `node` is not inside a function / class / lambda / comprehension of the cell"""
        if not hasattr(self, "_parents"):
            self._parents = {}
        if i not in self._parents:
            par = {}
            for st in self.trees[i].body:
                for m in ast.walk(st):
                    for ch in ast.iter_child_nodes(m):
                        par[id(ch)] = m
            self._parents[i] = par
        par = self._parents[i]; x = par.get(id(node))
        while x is not None:
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return False
            x = par.get(id(x))
        return True

    def _assigned_before_in_cell(self, i, n):
        """a Name read at cell top-level whose cell binds it earlier at top level (so it is a cell-local value)"""
        pos = (n.lineno, n.col_offset)
        return any(name == n.id and p < pos for name, p in self._bindings(i))

    def _uses(self, i, node, need):
        b = self.sb[i]
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and id(n) in b.name_scope and resolve(n.id, b.name_scope[id(n)]) == "global":
                if n.id in self.G or n.id in need:
                    return True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "globals":
                return True
        return False

    # ---- edits for one cell
    def ctx_expr(self, owner, n):
        if owner is None or isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return "ctx"
        for m in owner.body:                                       # class: the method that contains n
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(x is n for x in ast.walk(m)):
                if not m.args.args:
                    self.report["class"].append(f"{owner.name}.{m.name}: no self parameter")
                    return "ctx"
                if any(isinstance(d, ast.Name) and d.id in ("staticmethod", "classmethod") for d in m.decorator_list):
                    self.report["class"].append(f"{owner.name}.{m.name}: static/class method uses ctx")
                return f"{m.args.args[0].arg}.ctx"
        self.report["class"].append(f"{owner.name}: class body (not a method) uses a ctx name at line {n.lineno}")
        return "ctx"

    def cell_edits(self, i):
        T, tree, b = self.texts[i], self.trees[i], self.sb[i]
        edits = []                 # (start, end, text)
        deferred = []              # default-argument spans: (def node, arg name, start, end)
        inserts = defaultdict(list)
        self.uses_partial = getattr(self, "uses_partial", set())
        self.uses_nbdefault = getattr(self, "uses_nbdefault", set())

        for st in tree.body:
            owner = st if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None
            # 1. default arguments of module-level functions that read globals
            hoisted_funcs = []
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                hoisted_funcs = [st]
            elif isinstance(st, ast.ClassDef):
                hoisted_funcs = [m for m in st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for f in hoisted_funcs:
                a = f.args
                pos = a.posonlyargs + a.args
                pairs = list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + [(x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
                for arg, d in pairs:
                    if any(isinstance(n, ast.Name) and (n.id in self.G or n.id in self.need) and resolve(n.id, b.name_scope[id(n)]) == "global"
                           for n in ast.walk(d) if id(n) in b.name_scope):
                        s, e = T.node_span(d)
                        deferred.append((f, arg.arg, s, e, owner))
            # 2. names
            for n in ast.walk(st):
                if isinstance(n, ast.Name) and id(n) in b.name_scope and resolve(n.id, b.name_scope[id(n)]) == "global":
                    s, e = T.node_span(n)
                    if n.id in self.G:
                        edits.append((s, e, f"{self.ctx_expr(owner, n)}.{n.id}"))
                    elif n.id in self.defs and not isinstance(n.ctx, ast.Load):
                        # a function name rebound by a cell (`f = g`): the new binding is run state
                        edits.append((s, e, f"{self.ctx_expr(owner, n)}.{n.id}"))
                        self.report["function rebound at run time (now ctx.NAME)"].append(f"cell {i} line {n.lineno}: {n.id}")
                    elif n.id in self.need and not self._is_call_func(st, n) and isinstance(self.defs[n.id][1], ast.ClassDef):
                        self.report["class"].append(f"cell {i} line {n.lineno}: class {n.id} (needs ctx) used as a value")
                    elif n.id in self.need and not self._is_call_func(st, n):
                        edits.append((s, e, f"functools.partial({n.id}, {self.ctx_expr(owner, n)})")); self.uses_partial.add(i)
                if isinstance(n, ast.Call):
                    f = n.func
                    if isinstance(f, ast.Name) and id(f) in b.name_scope and resolve(f.id, b.name_scope[id(f)]) == "global":
                        if f.id in self.need:
                            p = T.src.index("(", T.node_span(f)[1])
                            edits.append((p + 1, p + 1, self.ctx_expr(owner, n) + (", " if (n.args or n.keywords) else "")))
                        elif f.id == "globals":
                            s, e = T.node_span(f)
                            edits.append((s, e, f"{self.ctx_expr(owner, n)}.globals"))
                if isinstance(n, ast.Global):
                    names = [x for x in n.names if x in self.G]
                    if names:
                        s, e = T.node_span(n)
                        edits.append((s, e, "pass  # notebook: " + T.src[s:e]))
            # 3. ctx parameter of module-level functions / classes
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name in self.need:
                m = re.compile(r"def\s+" + re.escape(st.name) + r"\s*\(").search(T.src, T.node_span(st)[0])
                a = st.args; has = bool(a.posonlyargs or a.args or a.vararg or a.kwonlyargs or a.kwarg)
                edits.append((m.end(), m.end(), "ctx, " if has else "ctx"))
            if isinstance(st, ast.ClassDef) and st.name in self.need:
                init = next((m for m in st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == "__init__"), None)
                if init is None:
                    self.report["class"].append(f"{st.name}: needs ctx but has no __init__")
                else:
                    sarg = init.args.args[0]; s, e = T.node_span(sarg)
                    edits.append((e, e, ", ctx"))
                    self._body_insert(T, init, inserts, f"{sarg.arg}.ctx = ctx", f"{sarg.arg}.ctx = ctx")
        # deferred defaults: replace by NB_DEFAULT, resolve at the start of the body
        for f, argname, s, e, owner in deferred:
            inner = [x for x in edits if s <= x[0] and x[1] <= e]
            for x in inner:
                edits.remove(x)
            expr = apply_edits(T.src, inner, s, e)
            edits.append((s, e, "NB_DEFAULT")); self.uses_nbdefault.add(i)
            self._body_insert(T, f, inserts, f"if {argname} is NB_DEFAULT: {argname} = {expr}",
                              f"{argname} = {expr} if {argname} is NB_DEFAULT else {argname}")
        for pos, txts in inserts.items():
            edits.append((pos, pos, "".join(txts)))
        return edits

    def _body_insert(self, T, f, inserts, line_stmt, inline_stmt):
        """insert a statement at the start of function f's body: on its own line, or inline (`stmt; `) for a one-line body"""
        first = f.body[1] if (len(f.body) > 1 and self._is_docstring(f.body[0])) else f.body[0]
        line = T.lines[first.lineno - 1]
        before = line.encode("utf-8")[:first.col_offset].decode("utf-8", errors="replace")
        if before.strip():                                   # `def f(...): stmt` on one line
            inserts[T.off(first.lineno, first.col_offset)].append(inline_stmt + "; ")
        else:
            inserts[T.starts[first.lineno - 1]].append(f"{before}{line_stmt}\n")

    @staticmethod
    def _is_docstring(st):
        return isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)

    def _is_call_func(self, st, n):
        for m in ast.walk(st):
            if isinstance(m, ast.Call) and m.func is n:
                return True
        return False

    # ---- output
    def segments(self, i):
        """top-level statements with the comment lines before them: [(kind, stmt, start_offset, end_offset)]"""
        T = self.texts[i]
        items = self.top_items(i)
        out = []
        prev_end_line = 0
        for k, (kind, st) in enumerate(items):
            first = min([st.lineno] + [d.lineno for d in getattr(st, "decorator_list", [])])
            start_line = prev_end_line + 1
            end_line = st.end_lineno
            if k == len(items) - 1:
                end_line = len(T.lines)
            out.append((kind, st, T.starts[start_line - 1], T.starts[end_line] if end_line < len(T.starts) else len(T.src), first))
            prev_end_line = end_line
        return out

    def build(self):
        spec = self.spec
        self.analyse()
        modules = defaultdict(lambda: dict(cells=[], defs=[], body=[], used=set()))
        self.cell_funcs = []
        for i in sorted(self.trees):
            mod, fname = spec["cells"][i]
            if mod is None:
                continue
            T = self.texts[i]; edits = self.cell_edits(i)
            mls = T.multiline_string_lines()
            M = modules[mod]; M["cells"].append(i)
            procedural = []
            for kind, st, s, e, first in self.segments(i):
                if kind == "import":
                    continue
                if kind == "config":
                    continue
                if kind in ("def", "class") and self.defs[st.name][1] is not st:
                    j = self.defs[st.name][0]                       # replaced by a later cell's definition: only that one is in effect
                    M["body"].append(f"# {st.name}: notebook cell {i} defined it, cell {j} replaces it -> module {spec['cells'][j][0]}\n")
                    continue
                txt = apply_edits(T.src, edits, s, e)
                if kind in ("def", "class"):
                    M["body"].append(txt.rstrip() + "\n")
                    M["defs"].append(st.name)
                else:
                    start_line = T.src.count("\n", 0, s) + 1
                    lines = txt.splitlines(keepends=True)
                    ind = []
                    for k, l in enumerate(lines):
                        ln = start_line + k
                        ind.append(l if (ln in mls or not l.strip()) else "    " + l)
                    procedural.append("".join(ind))
            if procedural and any(p.strip() and not all(x.strip().startswith("#") for x in p.splitlines() if x.strip()) for p in procedural):
                if not fname:
                    self.report["cells"].append(f"cell {i} has top-level code but no function name in the spec")
                    fname = f"cell_{i}"
                body = "".join(procedural).rstrip() + "\n"
                M["body"].append(f"def {fname}(ctx):\n    \"\"\"Notebook cell {i}.\"\"\"\n" + body)
                self.cell_funcs.append((mod, fname, i))
            # names this module uses
            for j, n, st, owner in self.occ:
                if j == i:
                    M["used"].add(n.id)
        return modules

    def render(self, modules):
        spec = self.spec
        files = {}
        def_mod = {}
        for mod, M in modules.items():
            for d in M["defs"]:
                def_mod[d] = mod
        for mod, M in modules.items():
            used = M["used"]
            imps = sorted({self.imports[n] for n in used if n in self.imports and n not in M["defs"]})
            if any(c in getattr(self, "uses_partial", set()) for c in M["cells"]):
                imps = sorted(set(imps) | {"import functools"})
            local = defaultdict(set)
            for n in used:
                if n in def_mod and def_mod[n] != mod:
                    local[def_mod[n]].add(n)
            hdr = [f'"""{spec["titles"].get(mod, mod)}\nSource: {spec["notebook"]} cell(s) {", ".join(map(str, M["cells"]))}.\n"""']
            hdr += imps
            if any(c in getattr(self, "uses_nbdefault", set()) for c in M["cells"]):
                hdr.append(f"from {spec['common_import']}.context import NB_DEFAULT")
            for m2 in sorted(local):
                hdr.append(f"from .{m2} import {', '.join(sorted(local[m2]))}")
            body = "\n\n".join(M["body"])
            for a, b_ in spec.get("text_replace", ()):
                body = body.replace(a, b_)
            for name, line in spec.get("extra_imports", {}).items():
                if re.search(r"(?<![\w.])" + re.escape(name) + r"\(", body):
                    hdr.append(line)
            files[mod] = re.sub(r"\n{4,}", "\n\n\n", "\n".join(hdr) + "\n\n\n" + body)
        # deliberate, reviewed edits (each one is listed in NOTES.md); every `old` must occur exactly once
        for mod, old, new in spec.get("post_edits", ()):
            n = files[mod].count(old)
            if n != 1:
                raise SystemExit(f"post_edit in {mod}: expected 1 occurrence, found {n}: {old[:80]!r}")
            files[mod] = files[mod].replace(old, new)
        return files

    def config_draft(self):
        out = []
        for i, st in self.config:
            T = self.texts[i]
            last = T.lines[st.end_lineno - 1]
            tail = last.encode("utf-8")[st.end_col_offset:].decode("utf-8", errors="replace")
            com = tail.split("#", 1)[1].strip() if "#" in tail else ""
            out.append((i, self._assign_names(st), ast.get_source_segment(T.src, st.value), com, st.lineno))
        return out


def main():
    spec_name = sys.argv[1]
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.import_module(f"specs.{spec_name}").SPEC
    c = Converter(spec)
    mods = c.build()
    files = c.render(mods)
    out_dir = ROOT / spec["out_dir"]
    for k, v in c.report.items():
        print(f"== {k} ({len(v)})"); print("\n".join("   " + x for x in v[:200]))
    print("== shared names (ctx):", len(c.G)); print("== functions/classes taking ctx:", len(c.need))
    print("== cell functions:", [(m, f, i) for m, f, i in c.cell_funcs])
    if "--write" in sys.argv:
        out_dir.mkdir(parents=True, exist_ok=True)
        for mod, txt in files.items():
            p = out_dir / f"{mod}.py"
            if p.exists() and "--force" not in sys.argv:
                print("   exists, not overwritten:", p); continue
            p.write_text(txt, encoding="utf-8"); print("   wrote", p)
        draft = ROOT / spec.get("draft_dir", ".") / f"{spec_name}_config_draft.txt"
        with open(draft, "w", encoding="utf-8") as f:
            for i, names, val, com, ln in c.config_draft():
                f.write(f"cell {i} line {ln}: {', '.join(names)} = {val}    # {com}\n")
        json.dump(dict(G=sorted(c.G), need=sorted(c.need), cell_funcs=c.cell_funcs, config=sorted(c.config_names)),
                  open(ROOT / spec.get("draft_dir", ".") / f"{spec_name}_names.json", "w"), indent=1)
        print("   wrote", draft)


if __name__ == "__main__":
    main()
