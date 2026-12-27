---
title: Walkthroughs
status: draft
updated: 2026-12-26
---

# Walkthroughs

A walkthrough shows a solution being developed. The solving cell grows a step at a time, in the order the problem is thought through, and each step has what kiloJoule shows for the cell so far and a few sentences on why the step is taken. Unknowns are marked until the last pieces go in.

Step through this one with the buttons, the dots or the arrow keys, or press **Play**:

<iframe class="kj-walkthrough" src="_static/walkthroughs/cooling-a-plate.html" title="Walkthrough: heat lost from a warm plate, in six steps" loading="lazy" style="width: 100%; height: 820px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>
<script>
/* a walkthrough's page says how tall it is, so its frame fits each step */
window.addEventListener("message", (event) => {
  if (!event.data || !event.data.kjWalkthrough) return;
  for (const frame of document.querySelectorAll("iframe.kj-walkthrough")) {
    if (frame.contentWindow === event.source) frame.style.height = event.data.height + "px";
  }
});
</script>

Every step is run: the page shows what kiloJoule gave for that cell, not a drawing of it. This is a first version, made by a tool in the repository, [tools/build_walkthrough.py](https://github.com/johnfmaddox/kilojoule/blob/devel/tools/build_walkthrough.py), and not yet a part of the package.

## Writing one

A walkthrough is a Markdown file, which also reads as a lesson wherever Markdown is shown. The one above is [docs/walkthroughs/cooling-a-plate.md](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/walkthroughs/cooling-a-plate.md):

````text
# Heat lost from a warm plate

Air at 20 °C and 1 atm blows at 2 m/s along a flat plate 0.5 m long. …

```python setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
…
```

## Start from what's asked

The heat rate is Newton's law of cooling. …

```python
h_bar = Unknown("W/m^2/K")
Qdot_conv = (h_bar*A_s*(T_s - T_inf)).to("W")
```

## Get the coefficient from a Nusselt number

In convection, $\overline{h}$ comes out of a Nusselt number, by its definition. …

```python above Qdot_conv
Nu_L == h_bar*L/k_air
```
````

| In the file | Is |
| --- | --- |
| `# Title`, then text | the title and the problem's statement, shown above every step |
| a `python setup` code block | the notebook's first cell: the imports, `kj.setup(...)` and the givens. It runs before every step, and the page keeps it folded away above the cell. |
| `## Heading`, then text | a step and what's said about it. `$…$` is math, as in a notebook, so a dollar sign is written `\$`. |
| a `python` code block in a step | lines the step adds to the solving cell |

A code block says where its lines go, after the word `python`:

| Written | The lines go |
| --- | --- |
| `python` or `python end` | after the cell's last line |
| `python top` | before its first line |
| `python above TEXT` | before the line that starts with TEXT |
| `python below TEXT` | after the line that starts with TEXT |
| `python replace TEXT` | in place of the line that starts with TEXT |

TEXT has to mean one line. When two lines start alike, give more of the line: `above Nu_L ==`, not `above Nu_L`. A step with no code block shows the cell as the step before left it, which suits a closing remark.

The solving cell starts with `%%showcalc --solve`. For another first line, put `cell:` in YAML front matter:

```yaml
---
cell: "%%showcalc"
---
```

Write names that are unknown at a step as `Unknown(...)`, or leave them undefined. A name the preset already has, such as `h` or `k` in `"heat transfer"`, is a column of the states table and isn't taken as unknown; `h_bar` and `k_air` are free.

## Building

```bash
python tools/build_walkthrough.py                    # every docs/walkthroughs/*.md
python tools/build_walkthrough.py lesson.md -o out   # one file, to a folder
```

The cell at each step is run in a kernel of its own, as a notebook run from the top would give it. A step that raises an error or warns stops the build and shows the cell. Six steps take a minute or two.

It writes two files for each walkthrough, into `docs/_static/walkthroughs` unless `-o` says where:

| File | Is | Use it |
| --- | --- | --- |
| `NAME.html` | the page above: every step, its styles and its script in one file of about 60 kB. Only MathJax is fetched when it's opened. | from a disk, on any web server, or in a frame, as this page does. `NAME.html#4` opens at step 4. |
| `NAME.gif` | the steps as an animated picture, each up long enough to read (about 0.5 MB). It needs Edge or Chrome on the computer that builds it; `--no-gif` leaves it out. | where a script can't run: a README, a slide, an email |

## The page

- **Back**, **Next**, the dots and the left and right arrow keys move between steps; Home and End go to the first and the last. **Play** moves on by itself, giving each step time to be read.
- The lines a step adds are marked in the cell. A screen reader is told "added" before each.
- An equation wider than its panel is drawn smaller, so that all of it shows.
- Without JavaScript the page is all the steps in order.

To put a walkthrough in a page of your own, use a frame, and the few lines of script after it on this page's source if the frame should fit each step's height.

## Not here yet

- Spoken narration with captions, and handwritten work beside the steps.
- A page for each step as a PDF, for slides and print, and the same steps as a notebook.
- Steps that show pictures of an editor, for guides to the VS Code and JupyterLab extensions.
