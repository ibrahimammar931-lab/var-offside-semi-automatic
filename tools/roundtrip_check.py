"""Round-trip check of a converted notebook: the package code, with the mechanical rewrite undone
(ctx.X -> X, self.ctx.X -> X, f(ctx, ...) -> f(...), functools.partial(f, ctx) -> f, the ctx parameter removed,
NB_DEFAULT defaults restored, cell functions unwrapped), must have the SAME syntax tree as the notebook cells, statement by
statement. Every difference is printed (they must all be deliberate, reviewed edits, listed in NOTES.md).

usage: python tools/roundtrip_check.py <spec>   [--show]   (--show prints the two versions of each differing statement)
"""
from __future__ import annotations

import ast
import difflib
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nb2pkg import Converter  # noqa: E402


def is_ctx(e):
    return (isinstance(e, ast.Name) and e.id == "ctx") or (isinstance(e, ast.Attribute) and e.attr == "ctx" and isinstance(e.value, ast.Name))


class Undo(ast.NodeTransformer):
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if is_ctx(node.value):
            return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if (isinstance(f, ast.Attribute) and f.attr == "partial" and isinstance(f.value, ast.Name) and f.value.id == "functools"
                and len(node.args) == 2 and is_ctx(node.args[1])):
            return node.args[0]
        if node.args and is_ctx(node.args[0]):
            node.args = node.args[1:]
        if isinstance(f, ast.Name) and f.id == "show" and not node.args and not node.keywords:      # common.plotting.show() <- plt.show()
            node.func = ast.Attribute(value=ast.Name(id="plt", ctx=ast.Load()), attr="show", ctx=ast.Load())
        return node

    def _func(self, node):
        a = node.args
        for lst in (a.posonlyargs, a.args):
            for k, x in enumerate(lst):
                if x.arg == "ctx":
                    del lst[k]
                    break
        restored = {}
        body = []
        for st in node.body:
            if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Attribute) and st.targets[0].attr == "ctx"
                    and isinstance(st.value, ast.Name) and st.value.id == "ctx"):
                continue
            if (isinstance(st, ast.If) and isinstance(st.test, ast.Compare) and isinstance(st.test.comparators[0], ast.Name)
                    and st.test.comparators[0].id == "NB_DEFAULT" and len(st.body) == 1 and isinstance(st.body[0], ast.Assign)):
                restored[st.test.left.id] = st.body[0].value
                continue
            if (isinstance(st, ast.Assign) and isinstance(st.value, ast.IfExp) and isinstance(st.value.test, ast.Compare)
                    and isinstance(st.value.test.comparators[0], ast.Name) and st.value.test.comparators[0].id == "NB_DEFAULT"):
                restored[st.value.test.left.id] = st.value.body          # one-line body form: p = expr if p is NB_DEFAULT else p
                continue
            body.append(st)
        node.body = body or [ast.Pass()]
        pos = a.posonlyargs + a.args
        for k, d in enumerate(a.defaults):
            arg = pos[len(pos) - len(a.defaults) + k].arg
            if isinstance(d, ast.Name) and d.id == "NB_DEFAULT":
                a.defaults[k] = restored[arg]
        for k, (x, d) in enumerate(zip(a.kwonlyargs, a.kw_defaults)):
            if isinstance(d, ast.Name) and d.id == "NB_DEFAULT":
                a.kw_defaults[k] = restored[x.arg]
        self.generic_visit(node)
        return node

    visit_FunctionDef = _func
    visit_AsyncFunctionDef = _func


class Strip(ast.NodeTransformer):
    """drop `global` / `pass` statements (the converter turns `global X` into `pass`) on both sides"""
    def generic_visit(self, node):
        super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            v = getattr(node, field, None)
            if isinstance(v, list):
                v[:] = [s for s in v if not isinstance(s, (ast.Global, ast.Pass))] or ([ast.Pass()] if field == "body" else [])
        return node


def norm(node):
    node = Strip().visit(node)
    return ast.dump(node, include_attributes=False)


def check(spec_name, show=False, quiet=False):
    spec = importlib.import_module(f"specs.{spec_name}").SPEC
    conv = Converter(spec); conv.analyse()
    out_dir = ROOT / spec["out_dir"]
    import json
    names = json.load(open(ROOT / spec.get("draft_dir", ".") / f"{spec_name}_names.json"))
    cell_fn = {i: f for m, f, i in names["cell_funcs"]}

    pkg_defs, pkg_cells = {}, {}
    mods = sorted({m for m, _ in spec["cells"].values() if m})
    for m in mods:
        p = out_dir / f"{m}.py"
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                if st.name in cell_fn.values() and isinstance(st, ast.FunctionDef) and len(st.args.args) == 1 and st.args.args[0].arg == "ctx":
                    pkg_cells[st.name] = st
                else:
                    pkg_defs.setdefault(st.name, st)

    n_ok = n_bad = 0; bad = []
    for i in sorted(conv.trees):
        if spec["cells"][i][0] is None:
            continue
        proc_nb = []
        for kind, st in conv.top_items(i):
            if kind in ("import", "config"):
                continue
            if kind in ("def", "class"):
                if conv.defs.get(st.name, (None, None))[1] is not st:
                    continue                                   # redefined later in the notebook: the later one is the package's
                q = pkg_defs.get(st.name)
                a = norm(st)
                b = norm(Undo().visit(ast.parse(ast.unparse(q)).body[0])) if q is not None else None
                if a == b: n_ok += 1
                else: n_bad += 1; bad.append((i, st.name, st, q))
            else:
                proc_nb.append(st)
        if proc_nb:
            f = pkg_cells.get(cell_fn.get(i))
            if f is None:
                n_bad += 1; bad.append((i, f"<cell {i} code>", None, None)); continue
            body = [s for s in f.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and str(s.value.value).startswith("Notebook cell"))]
            ub = Undo().visit(ast.parse(ast.unparse(ast.Module(body=body, type_ignores=[])))).body
            A = [norm(s) for s in proc_nb]; B = [norm(s) for s in ub]
            A = [x for x in A if x != norm(ast.Pass())]; B = [x for x in B if x != norm(ast.Pass())]
            if A == B: n_ok += 1
            else:
                n_bad += 1
                bad.append((i, cell_fn.get(i), ast.Module(body=proc_nb, type_ignores=[]), ast.Module(body=ub, type_ignores=[])))
    expected = set(spec.get("expected_diffs", ()))
    n_exp = sum(1 for i, name, a, b in bad if name in expected)
    print(f"[{spec_name}] round trip: {n_ok} statement group(s) identical, {n_bad} different "
          f"({n_exp} deliberate, listed in the spec / NOTES.md; {n_bad - n_exp} unexpected)")
    for i, name, a, b in bad:
        print(f"   cell {i}: {name}" + ("   (deliberate)" if name in expected else "   <-- UNEXPECTED"))
        if show and a is not None and b is not None:
            ua = ast.unparse(Strip().visit(a)).splitlines(); ub_ = ast.unparse(Strip().visit(Undo().visit(b) if not isinstance(b, ast.Module) else b)).splitlines()
            for l in difflib.unified_diff(ua, ub_, "notebook", "package", lineterm="", n=1):
                print("      " + l)
    return n_bad - n_exp


if __name__ == "__main__":
    sys.exit(1 if check(sys.argv[1], show="--show" in sys.argv) else 0)
