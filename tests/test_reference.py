"""The reference (docs/reference/*.md) names what exists, and leaves out nothing a notebook reaches on ``kj``

The pages are written by hand: each lists its names in a table, then has autodoc write each one's
signature and docstring. So a name that's renamed or removed would only show as a warning in a docs
build, and a name that's added wouldn't show at all. These tests read the pages and check both, without
building the docs."""

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

import kilojoule as kj

PAGES = sorted((Path(__file__).resolve().parent.parent / "docs" / "reference").glob("*.md"))
DIRECTIVE = re.compile(r"^\.\. (auto\w+|py:\w+):: ([\w.]+)", re.M)
MEMBERS = re.compile(r"^\.\. auto\w+:: ([\w.]+)\n   :members: ([^\n]+)", re.M)
BLOCK = re.compile(r"^```\{eval-rst\}\n(.*?)^```$", re.M | re.S)


def _blocks(page):
    return "\n".join(BLOCK.findall(page.read_text(encoding="utf-8")))


def _resolve(path):
    """The object a dotted path names: the longest module it starts with, then attributes"""
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for part in parts[i:]:
            found = getattr(found, part)
        return found
    raise ImportError(path)


def _documented():
    return [(page.name, kind, target) for page in PAGES for kind, target in DIRECTIVE.findall(_blocks(page))]


def test_there_are_pages():
    assert len(PAGES) >= 12
    assert len(_documented()) > 150


@pytest.mark.parametrize("page, kind, target", _documented(), ids=lambda value: str(value))
def test_what_a_page_documents_exists(page, kind, target):
    found = _resolve(target)
    if kind == "autofunction":
        assert callable(found)
    elif kind in ("autoclass", "autoexception"):
        assert isinstance(found, type)
    if kind == "autoexception":
        assert issubclass(found, (Exception, Warning))
    if kind.startswith("auto"):
        assert (found.__doc__ or "").strip(), f"{target} has no docstring to show"


def test_each_member_a_page_names_exists():
    missing = [f"{page.name}: {target}.{member}" for page in PAGES for target, members in MEMBERS.findall(_blocks(page))
               for member in (m.strip() for m in members.split(",")) if not hasattr(_resolve(target), member)]
    assert missing == []


def test_nothing_is_documented_twice():
    targets = [target for _, _, target in _documented()]
    assert sorted(set(targets)) == sorted(targets)


def test_every_name_on_kj_is_in_the_reference():
    """A name is there when a page documents it (``kilojoule.NAME``), or writes it in a table or a
    sentence: `` `NAME` ``, `` `kj.NAME` ``, with or without ``()`` or an argument"""
    text = "\n".join(page.read_text(encoding="utf-8") for page in PAGES)
    documented = {target.split(".")[1] for _, _, target in _documented() if target.count(".") >= 1}
    written = set(re.findall(r"`(?:kj\.)?(\w+)(?:\([^`]*\)|\[[^`]*\])?`", text))
    left_out = sorted(name for name in dir(kj) if not name.startswith("_") and name not in documented | written)
    assert left_out == []


def test_the_pages_are_in_the_references_contents():
    index = (PAGES[0].parent / "index.md").read_text(encoding="utf-8")
    for page in PAGES:
        if page.name != "index.md":
            assert f"<{page.stem}>" in index, f"{page.name} isn't in the reference's contents"
            assert f"]({page.name})" in index, f"{page.name} isn't in the reference's table of pages"


# ------------------------------------------------- how a docstring is read (docs/conf.py)

def _conf():
    spec = importlib.util.spec_from_file_location("docs_conf", PAGES[0].parent.parent / "conf.py")
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    return conf


def _read(hook, text):
    lines = text.split("\n")
    hook(None, "function", "name", None, None, lines)
    return "\n".join(lines)


def test_a_starred_argument_isnt_read_as_emphasis():
    conf = _conf()
    assert _read(conf._starred_arguments, ":param *known: columns\n:param **by_name: by name\n:param x: 2*x and y**2") == (
        ":param \\*known: columns\n:param \\*\\*by_name: by name\n:param x: 2*x and y**2")


@pytest.mark.parametrize("docstring, shown", [
    ("A design variable: one the optimizer picks (roadmap\nfeature 14, D29), within a range", "A design variable: one the optimizer picks, within a range"),
    ("every other column is (re)computed (D35).", "every other column is (re)computed."),
    ("its QR codes (D115-D117; needs TeX's ``qrcode`` package)", "its QR codes (needs TeX's ``qrcode`` package)"),
    ("as the check does (``kj.check_solutions``, D86)", "as the check does (``kj.check_solutions``)"),
    ("the versions (D134; default: the file's, else version A for\n    all)", "the versions (default: the file's, else version A for\n    all)"),
    # a note that starts a line of a field's text leaves the line its indentation
    (":param versions: which each copy gets\n    (D134) by default the file's", ":param versions: which each copy gets\n    by default the file's"),
    ("a problem (D128) in a bank", "a problem in a bank"),
    # words that only look like a note are left alone
    ("the coefficient (D_AB), the diameter (D) and D2", "the coefficient (D_AB), the diameter (D) and D2"),
    ("no notes here (see the roadmap for more)", "no notes here (see the roadmap for more)"),
])
def test_a_decisions_number_is_left_out_of_the_reference(docstring, shown):
    assert _read(_conf()._internal_notes, docstring) == shown


# ------------------------------------------------- how the docstrings are written
#
# What the reference shows is written for whoever uses kiloJoule, in one style:
#
# - a summary of what the call does or what the thing is, with no period at its end (a colon, when an
#   example follows);
# - then what else there is to know, and an example;
# - then the fields: every argument in the signature's order as ``:param name:`` (a class's own values
#   as ``:ivar name:``), ``:returns:``, and ``:raises Error:``;
# - the types are type hints on the signature, not words in the text, and a default isn't repeated:
#   "(default: ...)" says what leaving an argument out means, when the signature doesn't;
# - nothing about how it's done inside, and no decision's number: those go in a comment by the code.

import ast
import inspect

_FIELD = re.compile(r"^:(param|ivar|returns?|raises)\b")
_NAMED = re.compile(r"^:(param|ivar) (?:\\?\*{0,2})(\w+):", re.M)
_OTHER_LAYOUT = re.compile(r"^\s*(Args|Arguments|Parameters|Returns|Raises|Yields|Attributes|Examples?|Notes?):?\s*\n(\s*-{3,}\s*\n)?",
                           re.M)
_DECISION = re.compile(r"\(D\d{1,3}\b|\bD\d{2,3}\)|roadmap feature|\(roadmap")


def _constructor(cls):
    """What a class is made with, as the reference shows it: its ``__new__`` or ``__init__``, its own or
    the nearest kiloJoule class's"""
    for klass in cls.__mro__:
        if not klass.__module__.startswith("kilojoule") or issubclass(klass, BaseException):
            return None
        for name in ("__new__", "__init__"):
            if name in vars(klass):
                found = vars(klass)[name]
                return found.__func__ if isinstance(found, staticmethod) else found
    return None


def _shown():
    """``(name, the callable whose signature is shown or None, its docstring's text, kind)`` for
    everything the reference documents with autodoc"""
    seen = []
    for page, kind, target in _documented():
        if not kind.startswith("auto"):
            continue
        found = _resolve(target)
        if isinstance(found, type):
            made = _constructor(found)
            text = inspect.getdoc(found) or ""
            if made is not None and inspect.getdoc(made) and made.__doc__:
                text += "\n\n" + inspect.cleandoc(made.__doc__)
            seen.append((target, made, text, "class"))
        else:
            seen.append((target, found, inspect.getdoc(found) or "", "function"))
    for page in PAGES:
        for target, members in MEMBERS.findall(_blocks(page)):
            cls = _resolve(target)
            for member in (m.strip() for m in members.split(",")):
                static = inspect.getattr_static(cls, member)
                if isinstance(static, property):
                    seen.append((f"{target}.{member}", static.fget, inspect.getdoc(static.fget) or "", "property"))
                else:
                    found = getattr(cls, member)
                    seen.append((f"{target}.{member}", found, inspect.getdoc(found) or "", "function"))
    return seen


def _parameters(function):
    return [p for p in inspect.signature(function).parameters.values()
            if p.name not in ("self", "cls") and not p.name.startswith("_")]


def test_what_the_reference_shows_has_type_hints():
    missing = []
    for name, function, _, kind in _shown():
        if function is None:
            continue
        signature = inspect.signature(function)
        bare = [p.name for p in _parameters(function) if p.annotation is inspect.Parameter.empty]
        if bare:
            missing.append(f"{name}: {', '.join(bare)}")
        if kind != "class" and signature.return_annotation is inspect.Signature.empty:
            missing.append(f"{name}: what it returns")
    assert missing == []


def test_every_argument_the_reference_shows_is_described():
    wrong = []
    for name, function, text, kind in _shown():
        if function is None or kind == "property":
            continue
        has = [p.name for p in _parameters(function)]
        described = [n for _, n in _NAMED.findall(text)]
        params = [n for k, n in _NAMED.findall(text) if k == "param"]
        if missing := [n for n in has if n not in described]:
            wrong.append(f"{name}: no :param for {', '.join(missing)}")
        if extra := [n for n in params if n not in has]:
            wrong.append(f"{name}: :param for {', '.join(extra)}, which it doesn't take")
        if [n for n in params if n in has] != [n for n in has if n in params]:
            wrong.append(f"{name}: its :param fields aren't in the signature's order")
    assert wrong == []


def test_the_docstrings_the_reference_shows_are_in_one_style():
    wrong = []
    for name, _, text, _ in _shown():
        if not text.strip():
            wrong.append(f"{name}: no docstring")
            continue
        summary = text.split("\n\n")[0].strip()
        if summary.endswith("."):
            wrong.append(f"{name}: its summary ends with a period")
        if "Default value" in text:
            wrong.append(f"{name}: '(Default value = ...)'; say what leaving it out means, '(default: ...)', or nothing")
        if _DECISION.search(text):
            wrong.append(f"{name}: a decision's number, which goes in a comment")
        if re.search(r"^:r?type\b", text, re.M):
            wrong.append(f"{name}: a :type or :rtype field; the type hint says it")
        if _OTHER_LAYOUT.search(text):
            wrong.append(f"{name}: sections of another layout (Args:, Parameters ----)")
        lines = text.split("\n")
        first = next((i for i, line in enumerate(lines) if _FIELD.match(line)), None)
        if first is not None:
            after = [line for line in lines[first:] if line.strip() and not _FIELD.match(line) and not line.startswith(" ")]
            if after:
                wrong.append(f"{name}: text after its fields ({after[0][:40]!r}); the fields come last")
    assert wrong == []


def test_no_docstring_in_the_library_has_another_layout():
    """Google's ``Args:`` and NumPy's underlined ``Parameters``, wherever they are"""
    root = PAGES[0].parent.parent.parent / "kilojoule"
    wrong = []
    for path in sorted(root.rglob("*.py")):
        if "templates" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                text = ast.get_docstring(node) or ""
                if _OTHER_LAYOUT.search(text) or re.search(r"^\s*:r?type\b", text, re.M):
                    wrong.append(f"{path.relative_to(root.parent)}:{node.lineno} {node.name}")
    assert wrong == []


# ------------------------------------------------- type hints, on everything public

def _modules():
    root = PAGES[0].parent.parent.parent / "kilojoule"
    for path in sorted(root.rglob("*.py")):
        yield path.relative_to(root.parent).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _public_functions(node, inside=False):
    """``(function, whether it's in a class)`` for each public function of a module, and each public
    method and ``__init__`` of its public classes"""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            if not child.name.startswith("_"):
                yield from _public_functions(child, True)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not child.name.startswith("_") or child.name == "__init__":
                yield child, inside
        elif isinstance(child, (ast.If, ast.Try, ast.With)):
            yield from _public_functions(child, inside)


def test_every_public_function_has_type_hints():
    missing = []
    for path, tree in _modules():
        for function, method in _public_functions(tree):
            a = function.args
            arguments = a.posonlyargs + a.args
            if method and not any(getattr(d, "id", "") == "staticmethod" for d in function.decorator_list):
                arguments = arguments[1:]  # self or cls
            arguments += a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]
            bare = [x.arg for x in arguments if x.annotation is None]
            if bare or function.returns is None:
                missing.append(f"{path}:{function.lineno} {function.name}: "
                               f"{', '.join(bare + ['what it returns'] * (function.returns is None))}")
    assert missing == []


def test_every_name_in_a_type_hint_is_imported():
    """A hint isn't evaluated, so one that names something the module doesn't have would go unnoticed"""
    import builtins

    wrong = []
    for path, tree in _modules():
        if "/templates/" in path:
            continue
        known = set(dir(builtins))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                known |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ClassDef):
                known.add(node.name)
            elif isinstance(node, ast.Assign):
                known |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(tree):
            hint = getattr(node, "annotation", None) or getattr(node, "returns", None)
            if hint is None:
                continue
            for part in ast.walk(hint):
                if isinstance(part, ast.Name) and part.id not in known:
                    wrong.append(f"{path}:{part.lineno} {part.id}")
    assert wrong == []
