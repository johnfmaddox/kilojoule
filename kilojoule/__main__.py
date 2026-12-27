"""``python -m kilojoule ...``: the ``kilojoule`` command (:mod:`kilojoule._cli`)"""

import sys

from ._cli import main

if __name__ == "__main__":
    sys.exit(main())
