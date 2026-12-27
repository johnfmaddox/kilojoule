---
title: Setup and settings
updated: 2026-12-27
---

# Setup and settings

What a notebook's first cell calls, and what changes how every cell after it behaves. [Setting up a notebook](../setup.md) is the guide.

## Setting up

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.setup()` | sets up a notebook: its subject, units and settings | [Setting up a notebook](../setup.md) |
| `kj.params` | kiloJoule's settings, read and changed by name | [Settings](../setup.md#settings) |
| `kj.ParameterError` | the error for a setting or a value that doesn't exist | [Mistakes it catches](../setup.md#mistakes-it-catches) |
| `kj.debug_logging()` | shows kiloJoule's debugging messages for a block of code | |

```{eval-rst}
.. autofunction:: kilojoule.setup
```

### `kj.params`

`kj.params` is the one object of the class below. `kj.params["display.significant_figures"]` reads a setting, and assigning to it changes one until `kj.setup()` runs again.

```{eval-rst}
.. autoclass:: kilojoule._params.Parameters
   :members: describe, context, update, reset, changed, defaults, keys

.. autoexception:: kilojoule.ParameterError

.. autoexception:: kilojoule.common.ProfileNotFoundWarning

.. autofunction:: kilojoule.debug_logging
```

## Names and symbols

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.set_latex()` | sets the symbol a name is shown as | [Names and symbols](../names.md) |
| `kj.Style` | how an unknown, a found value or a result is marked | [Styles by role](../styles.md) |

```{eval-rst}
.. autofunction:: kilojoule.set_latex

.. autoclass:: kilojoule.Style
```

## Property shortcuts

`kj.aliases` holds the short names of properties, such as `k` for thermal conductivity. `kj.setup(aliases=...)` sets them for a notebook. See [Property names](../property-names.md).

| Name | What it does |
| --- | --- |
| `kj.aliases.set()` | sets shortcuts for every property object |
| `kj.aliases.reset()` | goes back to kiloJoule's shortcuts |
| `kj.aliases.current()` | the shortcuts in effect |
| `kj.aliases.canonical()` | the full name a short name stands for |
| `kj.aliases.NAMES` | every full name, with what it is and its fixed short names |
| `kj.aliases.DEFAULTS` | kiloJoule's own shortcuts |

```{eval-rst}
.. autofunction:: kilojoule.aliases.set

.. autofunction:: kilojoule.aliases.reset

.. autofunction:: kilojoule.aliases.current

.. autofunction:: kilojoule.aliases.canonical
```

## Property conventions

A convention says where enthalpy and entropy are zero. `kj.setup(convention=...)` chooses one. See [Property conventions](../conventions.md).

| Name | What it does |
| --- | --- |
| `kilojoule.conventions.describe()` | what a convention sets, in words |
| `kilojoule.conventions.get()` | a convention by name |
| `kilojoule.conventions.Convention` | a convention: its reference states |

```{eval-rst}
.. autofunction:: kilojoule.conventions.describe

.. autofunction:: kilojoule.conventions.get

.. autoclass:: kilojoule.conventions.Convention
```

## Settings files

A `kilojoule.toml` holds a course's profile or your own display settings. See [Settings files](../settings.md), and `kilojoule settings` in [The `kilojoule` command](../command-line.md).

| Name | What it does |
| --- | --- |
| `kilojoule.settings.files()` | the settings files that apply to a folder's notebooks |
| `kilojoule.settings.check()` | what's wrong with a settings file |
| `kilojoule.settings.template()` | the text of a new `kilojoule.toml`, with its settings explained |

```{eval-rst}
.. autofunction:: kilojoule.settings.files

.. autofunction:: kilojoule.settings.check

.. autofunction:: kilojoule.settings.template
```
