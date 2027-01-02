"""Run each snippet's example and keep what it gives, for the extension to
show: a picture, or a ``%%kilojoule`` cell's Markdown

    python tools/build_snippet_outputs.py [ID ...]
"""

import base64
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from kilojoule import snippets

FOLDER = Path(snippets.__file__).parent / "outputs"
HEADER = ("import kilojoule as kj\nfrom kilojoule.symbols import *\n"
          "%config InlineBackend.figure_formats = ['png']\nkj.setup({preset!r}, quiet=True)")


def run(snippet, folder):
    """The outputs of its last cell"""
    cells = [HEADER.format(preset=snippet.preset), *(snippets.text_of(c) for c in snippet.cells({"kj"}))]
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(folder)}}).execute()
    return [o for c in notebook.cells[-1:] for o in c.outputs]


def keep(snippet, outputs):
    """Write the picture, else the Markdown or text; returns the path"""
    for old in FOLDER.glob(f"{snippet.id}.*"):
        old.unlink()
    data = [o.data for o in outputs if "data" in o]
    for d in data:
        if "image/png" in d:
            path = FOLDER / f"{snippet.id}.png"
            path.write_bytes(base64.b64decode(d["image/png"]))
            return path
    texts = [d.get("text/markdown") or _latex(d.get("text/latex")) or d.get("text/html") for d in data]
    embedded = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", "".join(filter(None, texts)))
    if embedded and "%%kilojoule" not in snippet.code:  # a captioned figure is HTML
        path = FOLDER / f"{snippet.id}.png"
        path.write_bytes(base64.b64decode(embedded.group(1)))
        return path
    text = "\n\n".join(t.strip() for t in texts if t)
    if not text:
        return None
    path = FOLDER / f"{snippet.id}.md"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def _latex(text):
    return text


def main():
    import tempfile

    FOLDER.mkdir(exist_ok=True)
    chosen = sys.argv[1:] or [s.id for s in snippets.load() if s.path.parent.name == "library"]
    failed = 0
    for id in chosen:
        snippet = snippets.get(id)
        try:
            with tempfile.TemporaryDirectory() as folder:
                outputs = run(snippet, folder)
        except Exception as error:
            failed += 1
            print(f"{id}: {str(error)[-700:]}")
            continue
        warned = "".join(o.get("text", "") for o in outputs if o.output_type == "stream")
        path = keep(snippet, outputs)
        print(f"{id}: {path.name if path else 'nothing shown'} {path.stat().st_size if path else ''}"
              + (f"  [{warned.strip()[:200]}]" if warned.strip() else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
