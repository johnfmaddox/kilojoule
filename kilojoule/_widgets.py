"""What the widget browsers share (``kj.formulas.browse()``,
``kj.problems.browse()``): the install hint, a Copy button, quoting"""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .formulas._code import Code

#: what to install for the widgets
INSTALL = 'pip install "kilojoule[widgets]"  (or: uv add ipywidgets)'


# a Copy button: the clipboard API where the page allows it, else the
# older copy command on a hidden text area (both need the click itself)
_COPY_SCRIPT = (
    "const b=this,t=b.dataset.code,done=()=>{b.textContent='Copied';"
    "setTimeout(()=>b.textContent='Copy',1500)},old=()=>{const a=document.createElement('textarea');"
    "a.value=t;a.style.position='fixed';a.style.opacity='0';document.body.appendChild(a);a.select();"
    "let ok=false;try{ok=document.execCommand('copy')}catch(e){}a.remove();"
    "ok?done():b.textContent='Select it, then Ctrl+C'};"
    "navigator.clipboard?navigator.clipboard.writeText(t).then(done,old):old()"
)


def copy_button(code: str | Code) -> str:
    """HTML for a button that copies `code` to the clipboard"""
    if not code:
        return ""
    data = html.escape(code, quote=True).replace("\n", "&#10;")
    return (f'<button class="jupyter-button widget-button" style="width:auto" title="Copy to the clipboard" '
            f'data-code="{data}" onclick="{html.escape(_COPY_SCRIPT, quote=True)}">Copy</button>')


def _string(text):
    """`text` as a Python string literal in double quotes"""
    return json.dumps(str(text), ensure_ascii=False)


def _escape(error):
    """`error` (or any text) safe to put in HTML"""
    return html.escape(str(error))
