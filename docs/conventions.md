---
title: Property conventions
status: draft
updated: 2026-12-18
---

# Property conventions

Enthalpy and entropy are known only up to a constant: property tables choose where they're zero. A convention is that choice, made once per substance and shared by `idealgas`, `realfluid` and `humidair`. An ideal-gas object and a real-fluid object for the same substance then agree at low pressure, and humid air's water agrees with steam's.

Differences such as h₂ − h₁ or s₂ − s₁ never depend on the convention. Absolute values do, and so does any sum of absolute values of different substances, such as Σ N h̄ in a reacting mixture.

## The built-in conventions

| Convention | Air | Water and other CoolProp fluids | Other gases (O, OH, NO, …) |
| --- | --- | --- | --- |
| `"standard"` (the default) | h = s = 0 at 0 °C and 101.325 kPa (ASHRAE's psychrometric zero) | CoolProp's reference state: the steam tables' zero for water, IIR for R-134a | formation basis |
| `"formation"` | formation basis | formation basis | formation basis |
| `"legacy"` | each module's own zero | each module's own zero | formation basis |

- **Formation basis**: h includes the enthalpy of formation and s is the absolute entropy at 1 bar, as in NASA's tables. Liquid water at 25 °C has h ≈ −15,866 kJ/kg under it, against the steam tables' 104.83 kJ/kg. A substance without formation data, such as most refrigerants, is an error under `"formation"`, and the message suggests `convention="standard"` for that object.
- **Legacy** gives the values kiloJoule gave before 0.7. Its zeros are NASA's formation basis in `idealgas`, CoolProp's reference state in `realfluid` (air: 399.3 kJ/kg at 0 °C), and ASHRAE's in `humidair`.
- Air's zero under `"standard"` is a state of real air. The ideal gas has h = 0.28 kJ/kg and s = 0.0009 kJ/(kg·K) there, which is real air's departure from ideal at 1 atm.

> [!note] Reacting mixtures
>
> Under `"standard"`, the substances in one reaction can have unrelated zeros, so an energy balance written with absolute enthalpies (Σ N h̄) is right only under `"formation"`. The textbook method, h̄°f + (h̄ − h̄°), is right under any convention. `kilojoule.reactions`, `tables.combustion`, and each substance's `HHV`, `LHV` and `ho_f_molar` use formation data directly, whatever the convention.

## Choosing one

A notebook names its convention. No file changes it by itself.

```python
kj.setup("thermo", convention="formation")                    # every object created afterwards
water = kj.realfluid.Properties("water", convention="legacy")   # one object
kj.params["properties.convention"]                            # the session's: "standard"
```

`kj.setup()` names a convention other than `"standard"` in the line it prints. Each object's `.convention` gives its name, and `.source` says where that substance's h and s are zero.

## Defining one

A convention of your own goes in a `kilojoule.toml` under `[conventions.<name>]`. It starts from a built-in one (`base`, `"standard"` if left out) and sets some substances' zeros. kiloJoule looks for it in:

1. a `kilojoule.toml` in the notebook's folder or a folder above it, such as a course folder
2. your own `kilojoule.toml` (`%APPDATA%\kilojoule` on Windows, `~/.config/kilojoule` elsewhere)
3. the file `kj.setup(config=...)` names

A name that isn't found is an error that lists where kiloJoule looked. The built-in names always mean the built-in conventions and can't be redefined.

Profiles (`[profiles.<name>]`) are found the same way. A profile that isn't found is a warning, not an error: `kj.setup()` says where it looked and goes on with the preset's defaults, so a notebook copied away from its course folder still runs, in the preset's units. A convention a found profile names still has to exist.

```toml
[conventions.me321]
base = "standard"
R134a = "ASHRAE"     # h = s = 0 for saturated liquid at -40 °C
CO2 = "formation"
nitrogen = { T = "0 degC", p = "1 atm", h = "0 kJ/kg", s = "0 kJ/kg/K" }

[profiles.me321]
convention = "me321"
units = { system = "kSI", T = "degC" }
```

Substances are named as the registry takes them ([Substances](substances.md)). An entry is one of:

| Entry | Zero |
| --- | --- |
| `"IIR"` | h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C |
| `"ASHRAE"` | h = s = 0 for saturated liquid at −40 °C |
| `"NBP"` | h = s = 0 for saturated liquid at the normal boiling point |
| `"CoolProp"` | CoolProp's own reference state for the fluid |
| `"formation"`, `"standard"`, `"legacy"` | that convention's zero for the substance |
| `{ T = …, p = …, h = …, s = … }` | the given h and s at T and p (or T and quality `x`), each a value with its units, per kg or per kmol; h and s are 0 if left out |

A state is the real fluid's where CoolProp has the substance, and the ideal gas's otherwise (T and p only). The named states need CoolProp.

## How it's applied

Each module adds a constant Δh and Δs to its own values, and takes them off h, u and s given as inputs, so `T(h=…)` and `T(s=…, p=…)` invert exactly. Humid air's values are per kg of dry air, so they move by dry air's constant plus the humidity ratio times water's. A humid-air state fixed by h or s then needs w as well, under any convention that moves air or water.

Between CoolProp's zeros and NASA's, the constants come from CoolProp's ideal-gas part and NASA's fits at 25 °C and 1 bar. The two agree exactly there and within about 0.1% of h elsewhere, as closely as the two sources' ideal-gas heat capacities agree. CoolProp's `set_reference_state` isn't used, since it changes every object of a fluid in the Python session.
