"""Make the copy of MathJax that a walkthrough's page carries (kilojoule/walkthrough/_mathjax/)

    python tools/build_mathjax.py

It fetches MathJax's script and its fonts, checks each against the hash
written here, and packs them into one compressed script. The page unpacks
it when it's opened, so its equations are set without the internet. The
files are used as they are: only the packing is kiloJoule's.

To take another version, change `VERSION`, and `HASHES` to what
https://data.jsdelivr.com/v1/packages/npm/mathjax@VERSION?structure=flat
says, then look at a page or two: `player.html` reaches into MathJax to
give it the fonts.
"""

import base64
import gzip
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "3.2.2"
SOURCE = f"https://cdn.jsdelivr.net/npm/mathjax@{VERSION}"
SCRIPT, FONTS = "es5/tex-chtml-full.js", "es5/output/chtml/fonts/woff-v2/"
FOLDER = Path(__file__).resolve().parents[1] / "kilojoule" / "walkthrough" / "_mathjax"
#: each file's SHA-256, in base64 as jsDelivr lists it
HASHES = {
    "LICENSE": "z8d0m5b2O9McPEK1xHG/dWgUBT6EfBDz6wA0F7xSPTA=",
    "es5/tex-chtml-full.js": "kbAFUDxdHwlYv01zraGjvjNZayxKtdoiJ38bDTFJtaQ=",
    "es5/output/chtml/fonts/woff-v2/MathJax_AMS-Regular.woff": "PeeE0HufqPEEwQkoqHjuh5zzMFyuUZXLpmPJwrsBles=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Calligraphic-Bold.woff": "rwRUKynqrARVChQMXxdgpkl4OYlCbyVAhVv0FXgZNn0=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Calligraphic-Regular.woff": "Jmg78gH7JYoiN9l1RhbenU7PTMHNOd0ZAkdt99dfHRY=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Fraktur-Bold.woff": "chkhurDQAev/AgbCTLXebKE2RnvxhDp6oyAwugYdHpI=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Fraktur-Regular.woff": "hwZz33LnD4fJGloxfVWMLDtUOSJkrXm7rcbUJK6HZf4=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Main-Bold.woff": "iLmMrTaIkV5Q2lVVP/atGF4NzhNLR/F26RsQD4qbF1w=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Main-Italic.woff": "NVJU25yhCgmjtfCSnXTrRnD0T76GTAdSagYhPgoMr2w=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Main-Regular.woff": "HLHDnqZC8mpN/tIwtK6hw8IYaJQh9unAp8GBFpPE+gc=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Math-BoldItalic.woff": "jqjbsbAub3MPVbTLXUE7eFufXDmAfQoPp9ogaggkpFc=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Math-Italic.woff": "oAm+pAT3pQDe1I+LmtnPFuElBLMZXdniWXUom4JWsPA=",
    "es5/output/chtml/fonts/woff-v2/MathJax_SansSerif-Bold.woff": "MnkhBLXvae3tkFttFZjtBdgIdoTTjnqU1S48OLoW9H4=",
    "es5/output/chtml/fonts/woff-v2/MathJax_SansSerif-Italic.woff": "/G3fXfQCsmPPsViu2OiZclQsNLcZzYex2zBGGYX3vVs=",
    "es5/output/chtml/fonts/woff-v2/MathJax_SansSerif-Regular.woff": "tBgTbjs4S6qt7LcL08SKjamCUhATCyiX24CMRO/Ig8s=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Script-Regular.woff": "r5b2fXrM9f0qSmgtC5+LM5+Opv40wxDBaUyLp/bdyW8=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Size1-Regular.woff": "xJgQtT7MDYfYAodixRiSQZfdnT+QWwj5nqJBMBCFucs=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Size2-Regular.woff": "MOiJtYy8Ua37sDirGpbcQCWqNUKjz/dxL8VezlEGdeI=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Size3-Regular.woff": "XNpBVjoJW9cMeOLdoT0PjLkixxyQ//0KAETGUXOmboM=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Size4-Regular.woff": "O8bsqufs9vjX+OoHvdusqGAeLLbonWrvWOeNn22KOY8=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Typewriter-Regular.woff": "xW2o1p8aAgi44HA2VsMmS23XSL1FJSTIKwOFtg9qaME=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Vector-Bold.woff": "NuDXLYp6/GlqPnpcc2mAdjRkDemwIle8pEe98SYiGic=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Vector-Regular.woff": "crxXM4bdHUjFu9KGMCyp40AMXrDymOfPv5RbnQj8aI8=",
    "es5/output/chtml/fonts/woff-v2/MathJax_Zero.woff": "SB45BCUIrjE6YGGK8eNxRquT6TJMmOTHi48X/lXUHgs=",
}


def fetched(name: str) -> bytes:
    """One of MathJax's files, or an error if it isn't the one that's meant"""
    with urllib.request.urlopen(f"{SOURCE}/{name}") as response:
        data = response.read()
    found = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    if found != HASHES[name]:
        raise SystemExit(f"{name}: its hash is {found}, not {HASHES[name]}")
    return data


def packed(files: dict) -> bytes:
    """The script with its fonts ahead of it, compressed; the same bytes each time"""
    fonts = {name.rsplit("/", 1)[1].removesuffix(".woff"): base64.b64encode(data).decode("ascii")
             for name, data in files.items() if name.startswith(FONTS)}
    script = f"window.kjFonts = {json.dumps(fonts, sort_keys=True)};\n".encode("ascii") + files[SCRIPT]
    return gzip.compress(script, 9, mtime=0)


def main() -> int:
    with ThreadPoolExecutor(8) as pool:
        files = dict(zip(HASHES, pool.map(fetched, HASHES)))
    FOLDER.mkdir(exist_ok=True)
    data = packed(files)
    (FOLDER / "mathjax.js.gz").write_bytes(data)
    (FOLDER / "LICENSE.txt").write_bytes(files["LICENSE"])
    print(f"MathJax {VERSION}: {len(data)/1000:.0f} kB, with {len(files) - 2} fonts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
