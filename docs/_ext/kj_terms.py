"""Sphinx extension: the docs as a wiki

A guide or a reference entry that uses a term links it to the page that
explains it, the first time each section (or each function's entry) uses
it. Nobody writes those links: the terms come from two places,

- ``glossary.md`` beside ``conf.py``: each ``### Heading`` there is an entry.
  A comment on the line after it, ``<!-- kj:terms quantity, amount -->``,
  lists the words that mean it; with none, the heading is the word; an
  empty one (``<!-- kj:terms -->``) is an entry nothing is linked to by
  itself, for a word too common to link wherever it's used.
- the concept pages of the formulas (``kilojoule/formulas/concepts``), each
  of which names its terms.

A plural is found too, and a hyphen for a space. A term isn't linked inside
code, math, a heading, a link, a signature, or what an example shows, and a
glossary entry isn't linked on the page the entry itself sends a reader to.
The link's tooltip is the entry's first sentence.

Three settings in ``conf.py``, for the places a word means something else:
``kilojoule_terms_skip`` lists the pages nothing is linked on (names with
``*``); ``kilojoule_terms_not`` the terms to leave alone on a page,
``{"uncertainty-theory": ["correlation"]}``; and ``kilojoule_terms_only``
the only pages a term is linked on, ``{"specific energy": ["channels"]}``.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import logging

logger = logging.getLogger(__name__)

_ENTRY = re.compile(r"^### +(?P<title>[^\n]+?)[ \t]*\n(?:<!--[ \t]*kj:terms(?P<terms>[^\n]*?)-->[ \t]*\n)?"
                    r"\s*\n(?P<text>.+?)(?=\n[ \t]*\n|\Z)", re.M | re.S)
_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
#: what a term is never linked inside
_NEVER = (nodes.reference, nodes.literal, nodes.literal_block, nodes.title, nodes.math, nodes.math_block,
          nodes.raw, nodes.comment, nodes.field_name, nodes.image, nodes.system_message, nodes.substitution_definition,
          addnodes.desc_signature, addnodes.toctree, addnodes.pending_xref)
#: containers whose text is a card, a button or an example's output
_NOT_IN = {"kj-topics", "kj-paths", "kj-band", "kj-links", "kj-output", "kj-chips", "kj-path", "kj-turn", "example",
           "toctree-wrapper"}


def _loose(term):
    return re.sub(r"[\s-]+", " ", term.replace("’", "'").strip().lower())


def _sentence(markdown):
    """The first sentence of an entry, as a tooltip: plain text"""
    text = _LINK.sub(r"\1", markdown)
    text = re.sub(r"\$([^$]*)\$", r"\1", text).replace("`", "").replace("*", "").replace("\\", "")
    text = re.sub(r"\s+", " ", text).strip()
    found = re.match(r"(.+?[.!?])(?: |$)", text)
    return (found.group(1) if found else text).replace('"', "'")


class Terms:
    """The terms, and where each one's page is: ``(docname, title, tooltip, home)`` by term"""

    def __init__(self, app):
        self.by_term = {}
        self.titles = {}   # a glossary entry's title, by its loose term, for its anchor
        source = Path(app.srcdir) / "glossary.md"
        if source.exists():
            for entry in _ENTRY.finditer(source.read_text(encoding="utf-8")):
                title, listed = entry["title"].strip(), entry["terms"]
                terms = [title] if listed is None else [t.strip() for t in listed.split(",") if t.strip()]
                home = _LINK.search(entry["text"])
                home = re.sub(r"(#.*|\.md)$", "", home.group(2).split("#")[0]) if home else None
                for term in terms:
                    self.by_term.setdefault(_loose(term), ("glossary", title, _sentence(entry["text"]), home))
        try:
            from kilojoule.formulas import _theory
            folder = Path(_theory.__file__).parent / "concepts"
            concepts, _ = _theory.read_concepts(folder)
        except Exception as error:   # the docs still build without the wiki's physics half
            logger.warning("kj_terms: the concepts weren't read (%s)", error)
            concepts = []
        where = app.config.kilojoule_formulas_dir.strip("/") if hasattr(app.config, "kilojoule_formulas_dir") else "formulas"
        for concept in concepts:
            for term in concept.terms:
                self.by_term.setdefault(_loose(term), (f"{where}/concepts/{concept.name}", None, _sentence(concept.summary), None))
        terms = sorted(self.by_term, key=len, reverse=True)
        self.pattern = re.compile(
            r"(?<![\w-])(?:" + "|".join(re.escape(t).replace(r"\ ", r"[\s-]+").replace("'", "['’]") for t in terms)
            + r")(?:s|es)?(?![\w-])", re.I) if terms else None

    def find(self, text):
        """The term a matched piece of text is, and what it names: ``(term, entry)``, or ``None``"""
        loose = _loose(text)
        for ending in ("", "s", "es"):
            if ending and not loose.endswith(ending):
                continue
            term = loose[:len(loose) - len(ending)] if ending else loose
            if term in self.by_term:
                return term, self.by_term[term]
        return None


def _anchor(env, title):
    """The id of a glossary entry's heading, as MyST gave it"""
    slugs = env.metadata.get("glossary", {}).get("myst_slugs") or {}
    for slug, (_line, ident, text) in slugs.items():
        if text.strip().lower() == title.lower():
            return ident
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


class TermLinks(SphinxPostTransform):
    default_priority = 900
    formats = ("html",)

    def run(self, **kwargs):
        env, docname = self.env, self.env.docname
        config = self.app.config
        if any(fnmatch.fnmatch(docname, pattern) for pattern in config.kilojoule_terms_skip):
            return
        terms = getattr(self.app, "_kj_terms", None)
        if terms is None:
            terms = self.app._kj_terms = Terms(self.app)
        if terms.pattern is None:
            return
        left_alone = {_loose(t) for t in config.kilojoule_terms_not.get(docname, ())}
        only = {_loose(term): pages for term, pages in config.kilojoule_terms_only.items()}
        seen = {}
        made = 0
        for text in list(self.document.findall(nodes.Text)):
            scope = self._scope(text)
            if scope is None:
                continue
            pieces, position, string = [], 0, str(text)
            for match in terms.pattern.finditer(string):
                found = terms.find(match.group())
                if found is None:
                    continue
                term, (target, title, tooltip, home) = found
                key = (target, title)
                pages = only.get(term)
                if (target == docname or home == docname or key in seen.setdefault(scope, set())
                        or term in left_alone or target not in env.found_docs
                        or (pages is not None and not any(fnmatch.fnmatch(docname, page) for page in pages))):
                    continue
                seen[scope].add(key)
                uri = self.app.builder.get_relative_uri(docname, target)
                if title is not None:
                    uri += "#" + _anchor(env, title)
                pieces.append(nodes.Text(string[position:match.start()]))
                link = nodes.reference("", "", nodes.Text(match.group()), internal=True, refuri=uri,
                                       reftitle=tooltip, classes=["kj-term"])
                pieces.append(link)
                position = match.end()
            if pieces:
                pieces.append(nodes.Text(string[position:]))
                text.parent.replace(text, [p for p in pieces if not isinstance(p, nodes.Text) or str(p)])
                made += len([p for p in pieces if isinstance(p, nodes.reference)])
        if made:
            logger.debug("kj_terms: %d link(s) in %s", made, docname)

    def _scope(self, text):
        """What a term is linked once in: the function's entry, or the page's section. ``None`` where
        nothing is linked"""
        scope, node = None, text.parent
        while node is not None:
            if isinstance(node, _NEVER):
                return None
            if isinstance(node, nodes.Element) and _NOT_IN.intersection(node.get("classes", ())):
                return None
            if scope is None and isinstance(node, addnodes.desc):
                scope = id(node)
            if scope is None and isinstance(node, nodes.section) and isinstance(node.parent, nodes.section) \
                    and isinstance(node.parent.parent, nodes.document):
                scope = id(node)
            if isinstance(node, nodes.document) and scope is None:
                scope = id(node)
            node = node.parent
        return scope


def setup(app):
    app.add_config_value("kilojoule_terms_skip", ["index", "glossary", "changelog", "authors", "license", "formulas/*"], "env")
    app.add_config_value("kilojoule_terms_not", {}, "env")
    app.add_config_value("kilojoule_terms_only", {}, "env")
    app.add_post_transform(TermLinks)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
