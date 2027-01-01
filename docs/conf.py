# This file is execfile()d with the current directory set to its containing dir.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
#
# All configuration values have a default; values that are commented out
# serve to show the default.

import os
import re
import sys
import inspect

# -- Path setup --------------------------------------------------------------

__location__ = os.path.join(
    os.getcwd(), os.path.dirname(inspect.getfile(inspect.currentframe()))
)

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
# NOTE: this repo uses a flat layout (kilojoule/ lives at the repo root, not
# under src/), so the docs root's parent is what needs to be on sys.path.
sys.path.insert(0, os.path.join(__location__, ".."))
# the docs' own extensions
sys.path.insert(0, os.path.join(__location__, "_ext"))

# -- The reference -----------------------------------------------------------
# docs/reference/*.md say what's documented, name by name: the functions and
# classes a notebook calls, grouped by what they're for. autodoc writes each
# one's signature and docstring, so it imports kilojoule: build in an
# environment where it is installed. sphinx-apidoc isn't used: it would list
# the internal and deprecated modules too, and miss a name like kj.setup,
# which lives in a private module.

# A class shows what its docstring says and what its __init__'s does: some
# describe their arguments in one and some in the other.
autoclass_content = "both"
# Members in the order a page names them, or the order they're written in.
autodoc_member_order = "bysource"
# An argument's type is shown with its description, from the type hint on the
# signature, so the signature itself stays short enough to read.
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"

# kiloJoule's Quantity is a class Pint builds, which calls itself
# pint.SubstanceQuantity. In the reference it goes by the name a notebook
# writes, which is also its entry's (reference/quantities.md).
try:
    from kilojoule.units import Quantity as _Quantity
except ImportError:
    pass
else:
    _Quantity.__module__ = "kilojoule"
    _Quantity.__qualname__ = _Quantity.__name__ = "Quantity"

# -- General configuration ---------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
# needs_sphinx = '1.0'

# Add any Sphinx extension module names here, as strings. They can be extensions
# coming with Sphinx (named 'sphinx.ext.*') or your custom ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.ifconfig",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "myst_parser",
    "sphinxcontrib.mermaid",
    # a page per built-in formula set, written into formulas/ each build
    "kilojoule.formulas._sphinx",
    # a term a guide or a reference entry uses links to the page that explains
    # it: the glossary (glossary.md) or a concept page of the formulas
    "kj_terms",
]

# The formula pages: the docs' contents (index.md) list the subjects and the
# concepts, so the pages' own first page doesn't list them again. A theory
# page that has a walkthrough shows the one built into _static/walkthroughs.
kilojoule_formulas_toctree = False
kilojoule_formulas_order = ["dynamics", "thermo", "fluids", "heat_transfer", "mass_transfer", "solids"]  # the order they're taught in
kilojoule_formulas_walkthroughs = "../_static/walkthroughs"

# Terms linked to the pages that explain them (docs/_ext/kj_terms.py). A word
# that means something else on a page is left alone there: a correlation
# between two uncertain values isn't a correlation of heat transfer data, and
# a plot's markers aren't a line's.
kilojoule_terms_not = {
    "uncertainty": ["correlation", "markers"],
    "uncertainty-theory": ["correlation", "continuity"],
    "uncertainty-data": ["correlation"],
}
# "Specific energy" is the open-channel one only on the channels' pages, and
# three words of solid mechanics are everyday words anywhere else
_SOLIDS = ["stress", "sections", "beams", "columns", "reference/solids"]
kilojoule_terms_only = {"specific energy": ["channels", "reference/fluids"],
                        "compatibility": _SOLIDS, "superposition": _SOLIDS, "crack": _SOLIDS}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# Source files: reStructuredText, and Markdown read by MyST.
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

# MyST: $...$ and $$...$$ as math, ::: fences for admonitions, and an anchor
# on each heading down to level 4, so links like [Decisions](#decisions)
# work. ```mermaid blocks, which GitHub and Obsidian draw, are drawn here too.
# amsmath: a \begin{align} block with no $$ around it is an equation, as in
# the outputs the front page includes (docs/front/out)
myst_enable_extensions = ["dollarmath", "colon_fence", "amsmath"]
myst_heading_anchors = 4
myst_fence_as_directive = ["mermaid"]

# The Markdown pages use GitHub/Obsidian callouts (> [!NOTE] ...), which MyST
# would show as a plain quote. Turn each into an admonition as it is read.
_CALLOUT = re.compile(r"^> ?\[!(\w+)\][+-]?([^\n]*)\n((?:>[^\n]*(?:\n|$))*)", re.M)
_ADMONITIONS = {"attention", "caution", "danger", "error", "hint",
                "important", "note", "tip", "warning", "seealso", "todo"}


def _callout(match):
    kind, title = match.group(1).lower(), match.group(2).strip()
    body = re.sub(r"^> ?", "", match.group(3), flags=re.M)
    if title or kind not in _ADMONITIONS:
        head = f":::{{admonition}} {title or kind.capitalize()}\n:class: {kind}\n"
    else:
        head = f":::{{{kind}}}\n"
    return f"{head}{body.rstrip()}\n:::\n"


def _markdown_callouts(app, docname, source):
    if str(app.env.doc2path(docname)).endswith(".md"):
        source[0] = _CALLOUT.sub(_callout, source[0])


# A docstring names a starred argument as it's written, ``:param *known:`` and
# ``:param **kwargs:``, which reStructuredText reads as the start of emphasis.
# Escape the stars as the docstring is read, so the library's docstrings can
# stay as they read best in the code.
_STARRED = re.compile(r"^(\s*:(?:param|type)\s+(?:[\w.]+\s+)?)(\*{1,2})(?=\w)")


def _starred_arguments(app, what, name, obj, options, lines):
    for i, line in enumerate(lines):
        lines[i] = _STARRED.sub(lambda m: m.group(1) + "\\*" * len(m.group(2)), line)


def setup(app):
    app.connect("source-read", _markdown_callouts)
    app.connect("autodoc-process-docstring", _starred_arguments)

# The encoding of source files.
# source_encoding = 'utf-8-sig'

# The master toctree document.
master_doc = "index"

# General information about the project.
project = "kiloJoule"
copyright = "2021, Jack Maddox"

# The version info for the project you're documenting, acts as replacement for
# |version| and |release|, also used in various other places throughout the
# built documents.
#
# The short X.Y version.
version = ""  # Is set by calling `setup.py docs`
# The full version, including alpha/beta/rc tags.
release = ""  # Is set by calling `setup.py docs`

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
# language = None

# There are two options for replacing |today|: either, you set today to some
# non-false value, then it is used:
# today = ''
# Else, today_fmt is used as the format for a strftime call.
# today_fmt = '%B %d, %Y'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# front/out: what the front page's examples give (tools/build_front_page.py),
# included by index.md and not pages themselves. walkthroughs/*: what
# tools/build_walkthrough.py builds its pages from (docs/walkthroughs.md).
# These patterns are applied inside _static too, so "walkthroughs/*" would
# leave the built pages (_static/walkthroughs/*.html) out of the site.
# api: pages sphinx-apidoc writes, if it's run by hand.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "front/out", "walkthroughs/*.md",
                    "walkthroughs/*.ipynb", "api"]

# The reST default role (used for this markup: `text`) to use for all documents.
# default_role = None

# If true, '()' will be appended to :func: etc. cross-reference text.
# add_function_parentheses = True

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
# add_module_names = True

# If true, sectionauthor and moduleauthor directives will be shown in the
# output. They are ignored by default.
# show_authors = False

# The Pygments (syntax highlighting) style is the theme's: one for its
# light scheme and one for its dark.

# A list of ignored prefixes for module index sorting.
# modindex_common_prefix = []

# If true, keep warnings as "system message" paragraphs in the built documents.
# keep_warnings = False


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages: Furo, which has a light and
# a dark scheme, a list of the page's sections at the right, and a layout
# that works on a phone.
html_theme = "furo"

# Furo shows the logo for the reader's scheme (both within the static path,
# built by tools/build_logo.py) at the top of the sidebar. The logo has the
# name in it, so the name isn't written under it. Links and the sidebar's
# highlights take the logo's navy, lightened in the dark scheme so it reads.
html_theme_options = {
    "light_logo": "logo/kilojoule-logo.svg",
    "dark_logo": "logo/kilojoule-logo-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#1f4e79",
        "color-brand-content": "#1f4e79",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8ab8e6",
        "color-brand-content": "#8ab8e6",
    },
}

# The browser tab's title, without the version: a working copy's is long
html_title = "kiloJoule"

# Add any paths that contain custom themes here, relative to this directory.
# html_theme_path = []

# The name for this set of Sphinx documents.  If None, it defaults to
# "<project> v<release> documentation".
try:
    from kilojoule import __version__ as version
except ImportError:
    pass
else:
    release = version

# A shorter title for the navigation bar.  Default is the same as html_title.
# html_short_title = None

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
# html_logo = ""

# The favicon of the docs (16, 32 and 48 px), relative to this directory.
html_favicon = "_static/logo/favicon.ico"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# The docs' own styles: pictures on white in the dark scheme, and the front
# page's layout (its lead, its links, the outputs under each example)
html_css_files = ["kilojoule.css"]

# A walkthrough in a frame (the front page, walkthroughs.md) says how tall it
# is at each step; this makes its frame fit.
html_js_files = ["walkthrough-frame.js"]

# If not '', a 'Last updated on:' timestamp is inserted at every page bottom,
# using the given strftime format.
# html_last_updated_fmt = '%b %d, %Y'

# If true, SmartyPants will be used to convert quotes and dashes to
# typographically correct entities.
# html_use_smartypants = True

# Custom sidebar templates, maps document names to template names.
# html_sidebars = {}

# Additional templates that should be rendered to pages, maps page names to
# template names.
# html_additional_pages = {}

# If false, no module index is generated.
# html_domain_indices = True

# If false, no index is generated.
# html_use_index = True

# If true, the index is split into individual pages for each letter.
# html_split_index = False

# If true, links to the reST sources are added to the pages.
# html_show_sourcelink = True

# If true, "Created using Sphinx" is shown in the HTML footer. Default is True.
# html_show_sphinx = True

# If true, "(C) Copyright ..." is shown in the HTML footer. Default is True.
# html_show_copyright = True

# If true, an OpenSearch description file will be output, and all pages will
# contain a <link> tag referring to it.  The value of this option must be the
# base URL from which the finished HTML is served.
# html_use_opensearch = ''

# This is the file name suffix for HTML files (e.g. ".xhtml").
# html_file_suffix = None

# Output file base name for HTML help builder.
htmlhelp_basename = "kilojoule-doc"


# -- Options for LaTeX output ------------------------------------------------

latex_elements = {
    # The paper size ("letterpaper" or "a4paper").
    # "papersize": "letterpaper",
    # The font size ("10pt", "11pt" or "12pt").
    # "pointsize": "10pt",
    # Additional stuff for the LaTeX preamble.
    # "preamble": "",
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title, author, documentclass [howto/manual]).
latex_documents = [
    ("index", "user_guide.tex", "kiloJoule Documentation", "Jack Maddox", "manual")
]

# The name of an image file (relative to this directory) to place at the top of
# the title page.
# latex_logo = ""

# For "manual" documents, if this is true, then toplevel headings are parts,
# not chapters.
# latex_use_parts = False

# If true, show page references after internal links.
# latex_show_pagerefs = False

# If true, show URL addresses after external links.
# latex_show_urls = False

# Documents to append as an appendix to all manuals.
# latex_appendices = []

# If false, no module index is generated.
# latex_domain_indices = True

# -- External mapping --------------------------------------------------------
python_version = ".".join(map(str, sys.version_info[0:2]))
intersphinx_mapping = {
    "sphinx": ("http://www.sphinx-doc.org/en/stable", None),
    "python": ("https://docs.python.org/" + python_version, None),
    "matplotlib": ("https://matplotlib.org", None),
    "numpy": ("https://docs.scipy.org/doc/numpy", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/reference", None),
}
