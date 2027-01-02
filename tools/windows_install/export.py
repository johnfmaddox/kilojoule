"""Export a notebook as a PDF, and say how long it took: ``python export.py NOTEBOOK PDF``"""

import sys
import time

from kilojoule.export import export_pdf

if __name__ == "__main__":
    notebook, pdf = sys.argv[1:]
    start = time.perf_counter()
    export_pdf(notebook, output=pdf)
    print(f"{pdf}: {time.perf_counter() - start:.0f} s")
