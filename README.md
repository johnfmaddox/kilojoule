<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-logo-dark.png">
    <img alt="kiloJoule" src="https://raw.githubusercontent.com/johnfmaddox/kilojoule/main/docs/_static/logo/kilojoule-logo.png" width="300">
  </picture>
</h1>

![PyPI - Version](https://img.shields.io/pypi/v/kilojoule)
![PyPI - License](https://img.shields.io/pypi/l/kilojoule)
[![Tests](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml/badge.svg)](https://github.com/johnfmaddox/kilojoule/actions/workflows/tests.yml)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/johnfmaddox/kilojoule-binder/HEAD?urlpath=git-pull?repo=https://github.com/johnfmaddox/kilojoule-notebooks)

Convenience functions for solving thermodynamic and heat transfer problems

Installation
------------

```bash
pip install kilojoule
```

Description
===========

kilojoule is a Python module/package to provide convenience functions
for performing thermodynamic and heat transfer calculations.  The
primary use case for these functions is in scripts written to solve 
specific problems.  To that end, simplicity of syntax for variables
and readability of output are prioritized over speed.  Wrapper
functions are provided to pull thermodynamic properties from multiple 
sources (CoolProp for real fluids and NASA's fits for ideal gases) using 
a consistent syntax regardless of the source and including units 
(supplied by the Pint library) as an integral part of all calculations.  
Variable names are chosen to be consistent with those commonly used in 
the mechanical engineering texts.  

The [GitHub: kilojoule-notebooks](https://github.com/johnfmaddox/kilojoule-notebooks) repository contains Jupyter notebooks with detailed installation and usage instructions along with example notebooks.


