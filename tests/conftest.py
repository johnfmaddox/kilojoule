# -*- coding: utf-8 -*-
"""Shared test set-up for kilojoule."""

import os
import tempfile

# Keep the tests away from the user's own kilojoule.toml: its display
# settings would otherwise apply when kilojoule is imported. Set before
# any test module imports kilojoule.
os.environ["KILOJOULE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="kilojoule-config-")
