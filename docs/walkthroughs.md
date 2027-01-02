---
title: Walkthroughs
status: draft
updated: 2026-12-29
---

# Walkthroughs

A walkthrough shows a solution being developed. The solving cell grows a step at a time, in the order the problem is thought through, and each step has what kiloJoule shows for the cell so far and a few sentences on why the step is taken. Unknowns are marked until the last pieces go in.

Step through this one with the buttons, the dots or the arrow keys, press **Play**, or open **Contents** to go to a step:

<iframe class="kj-walkthrough" src="_static/walkthroughs/cooling-a-plate.html" title="Walkthrough: heat lost from a warm plate, in eight steps" loading="lazy" style="width: 100%; height: 820px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>

Every step is run: the page shows what kiloJoule gave for that cell, not a drawing of it. The same steps are also [a PDF, a page each](_static/walkthroughs/cooling-a-plate.pdf), to print or to read on a tablet.

There are two ways to write one, and one command builds both:

```bash
kilojoule walkthrough "Air Compressor.ipynb"
kilojoule walkthrough lesson.md
```

- **[From a notebook](#from-a-notebook)**, for a solution worked in kiloJoule or Python. Markers in the notebook say which step each line belongs to, so the solution and its walkthrough are one file.
- **[From a Markdown file](#from-a-markdown-file)**, for code in another language, a tour of a program, hand work alone, or a cell whose lines are replaced as it develops.

## From a notebook

This walkthrough is made from a notebook, [air-compressor.ipynb](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/walkthroughs/air-compressor.ipynb). Press **Play** to see its substeps come in one at a time, with what's said in the strip at the bottom:

<iframe class="kj-walkthrough" src="_static/walkthroughs/air-compressor-Walkthrough.html" title="Walkthrough: the power to run an air compressor, in four steps, from a notebook" loading="lazy" style="width: 100%; height: 820px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>

A `walkthrough=` marker gives the step, in the same brackets as kiloJoule's other [markers](calculations.md#markers):

```python
%%kilojoule --solve
#[walkthrough=2] The air coming in
"Its temperature and pressure are given, so the rest can be looked up."
specific_enthalpy[1] = air.specific_enthalpy(temperature=temperature[1])
"One of the two enthalpies is known now." #[script]
#[walkthrough=2.1] Its entropy, which the ideal compressor keeps
specific_entropy[1] = air.specific_entropy(temperature=temperature[1], pressure=pressure[1])

#[walkthrough=1]
Wdot_in = (mdot*(specific_enthalpy[2] - specific_enthalpy[1])).to("kW")  #[box]
```

Each step is like a slide: a title, a few sentences, the cells it works on and what they show. **A step's lines can be anywhere in the notebook.** Here the last line of the cell is step 1's, because the energy balance is what the solution starts from. With `--solve`, the names it needs are shown as unknown until the steps that find them.

### Where a marker goes

| Written | Marks |
| --- | --- |
| `x = 2*y  #[walkthrough=3]` | that statement, on however many lines it is |
| `#[walkthrough=3]` on a line of its own | everything below it in the cell, down to the next one |
| `#[box walkthrough=3]` on a line of its own | the statement below, as `box` does |
| `<!--[walkthrough=3]-->` on a line of its own in a Markdown cell | everything below it in the cell, down to the next one |
| `<!--[walkthrough=3]-->` at the end of a paragraph, a list item or a heading | that paragraph, item or heading |

It combines with other markers in one bracket: `#[3 find walkthrough=2.1] Compressor power`. The number can be:

| Number | Is |
| --- | --- |
| `walkthrough=3` | step 3 |
| `walkthrough=3.1`, `walkthrough=3.b` | a substep of step 3. A step's substeps have numbers or letters, not both. |
| `walkthrough=0` | there from the beginning. In Markdown it's the problem's statement, shown above every step. |
| `walkthrough=off` | not in the walkthrough at all |

- **Code with no marker is there from the beginning**: the imports, `kj.setup(...)` and the givens need none. The page has it folded away above the step's cells.
- **Markdown with no marker isn't shown**, except the problem's statement. That's the title and the cells under it that a student version keeps, unless something is marked `walkthrough=0`.
- **Cells that write or check answers, or export the notebook,** aren't run. The build says which it left out.
- **Steps are numbered in order from 1.** When a number is skipped, the ones after it move up and the build says so, so a step can be taken out without renumbering the rest.

### Text and titles

What's written for a step goes above its cells:

- **A string on a line of its own**, marked for a step, is the step's text. It isn't shown again with the code or its output. `t"..."` strings show [live values](equations.md#text-with-live-values), as they do in the notebook.
- **A string marked for a substep** is an item in a list below that text.
- **Words after the bracket** are the step's title, `#[walkthrough=2] The air coming in`, or a substep's item in the list, `#[walkthrough=2.1] Its entropy`. When the marker is also a rubric item, they're the item's label, and not in the walkthrough.
- **Markdown** marked for a step or a substep goes to the same places. A heading at the start of a step's Markdown is the step's title.
- A step with no title is "Step 2".

### What's said

Text marked `script` isn't on the page with the rest. It's what a presenter says: the step's notes, and the captions while the walkthrough plays.

```python
"The entropy isn't in the energy balance." #[walkthrough=2.1 script]
"So why look it up?"                       #[script]
```

```markdown
<!--[walkthrough=1 script] Write down what the question asks for,
before looking anything up. -->
```

- `script` by itself keeps the step it's under.
- **Captions** come a sentence or so at a time, in time to be read, and a step's or a substep's captions finish before the next comes.
- **Notes**, a button beside the steps, shows them all under the step, for whoever is presenting.
- **A recording** can take the place of reading it: [the recorder](#recording-it) opens a notebook too, and shows each step's script to read from.

### How it plays

**Play** goes through a step's substeps in turn. Each brings its item in the list, its lines in the cells and what they show. What came with a substep stays marked until the next step, with the newest standing out.

**Next**, **Back** and the arrow keys go from step to step, with each step shown whole. Page Down and Page Up, the keys of a presenter's remote, go a substep at a time. **Listen**, beside a step's title, plays that step alone.

At every step and substep the notebook is run from the top as it is there, in a kernel of its own, so what's shown is what that much of the notebook gives. A line can't use what a later step brings in, except in a `%%kilojoule --solve` cell, where a name with no value yet is an unknown. When a cell fails, the build stops and names the cell, the step and the error.

### The files handed out

The markers are taken out of every notebook kiloJoule makes from this one, and so is the text marked `script`: the [student version](assignments.md), the solution, the instructor's copy, the worksheet and the exports. Running the notebook shows neither. Text that isn't `script` stays, so a sentence written for a step is in the solution too, where it's written.

In a [problem folder](assignments.md#problem-folders), the walkthrough goes into `Solution/`. Anywhere else it's beside the notebook, as `<name>-Walkthrough.html` and `.pdf`.

## From a Markdown file

A walkthrough can also be a Markdown file, which reads as a lesson wherever Markdown is shown. The one at the top of this page is [docs/walkthroughs/cooling-a-plate.md](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/walkthroughs/cooling-a-plate.md):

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
| `![narration](clip.mp3)` in a step | a recording of the step's text, for a walkthrough that is read aloud ([Narration](#narration)) |
| a picture on a line of its own in a step | work done by hand, or a view of a program, shown beside the step's cell ([Pictures](#pictures)) |

A code block says where its lines go, after the word `python`:

| Written | The lines go |
| --- | --- |
| `python` or `python end` | after the cell's last line |
| `python top` | before its first line |
| `python above TEXT` | before the line that starts with TEXT |
| `python below TEXT` | after the line that starts with TEXT |
| `python replace TEXT` | in place of the line that starts with TEXT |

TEXT has to mean one line. When two lines start alike, give more of the line: `above Nu_L ==`, not `above Nu_L`. A step with no code block shows the cell as the step before left it, which suits a closing remark.

The solving cell starts with `%%kilojoule --solve`. For another first line, put `cell:` in YAML front matter:

```yaml
---
cell: "%%kilojoule"
---
```

The front matter can also have a `theme:`, a `language:` and `typing: off`; [Colors](#colors), [Other languages](#other-languages) and [The page](#the-page) say what they do.

Write names that are unknown at a step as `Unknown(...)`, or leave them undefined. A name the preset already has, such as `h` or `k` in `"heat transfer"`, is a column of the states table and isn't taken as unknown; `h_bar` and `k_air` are free.

## Narration

A walkthrough can be read aloud. Each step's text is recorded as a clip of its own, the clips are beside the walkthrough's file, and each is named in its step, the way a picture is named. [The recorder](#recording-it) does all three; this is what it writes:

```markdown
## Start from what's asked

![narration](cooling-a-plate/1-start.m4a)

The heat rate is Newton's law of cooling. …
```

- **Play** then plays each step's clip and moves on a moment after it ends. A step with no clip stays up long enough to read. **Listen**, beside a step's heading, plays that step alone.
- **The step's text is the captions.** It's on the page while its clip plays, with a bar beside it, so read the text as it's written, or change the text to what was said. In a notebook the captions are the text marked `script`.
- **In a notebook** nothing names the clips: they're in the folder `<name>-narration` beside it, each named for its step's title.
- **A clip for each step**, not one long recording, so a step can be recorded again, moved or dropped without the rest.
- **MP3, M4A, Ogg and WAV** files are taken. A phone's voice recorder gives M4A. Speech keeps well at 32 to 48 kbit/s, about 0.3 MB a minute; an uncompressed WAV is ten times that.
- **The clips go inside the page**, so it's still one file, larger by their size. The build says so when they pass 2 MB.
- A path with a space in it is written with `%20`, as in any Markdown link.

The GIF has no sound: it keeps its reading pace. Adding `?play` to a page's address starts it playing when it opens, though a browser may hold the sound back until the first click.

### Recording it

A recorder steps through the walkthrough with you and records each step while it's on the screen:

```bash
python tools/record_narration.py docs/walkthroughs/cooling-a-plate.md
python tools/record_narration.py "Air Compressor.ipynb"
```

The recorder is a program in kiloJoule's repository, and not in the package: run it from a copy of the repository.

It opens a page in the browser: the walkthrough, and above it the recorder. The browser asks once to use the microphone. Nothing leaves the computer; the page talks only to the program that opened it.

| Button | Key | Does |
| --- | --- | --- |
| **Record** | R | starts a take for the step that's showing |
| **Pause** | P | holds the take, and goes on with it when pressed again |
| **Stop** | S | ends the take. It's saved and cleaned at once. |
| **Play** | L | plays the take cleaned, as it will sound in the walkthrough |
| **Start over** | O | drops the take and records the step again |
| **Save and build** | | writes the clips, names them in the walkthrough's file, and builds its page |

- **Read a step, then press Next.** With *Next keeps recording* ticked, moving to the next step saves the take and starts the next step's, so a walkthrough is read through with one press of Record. Moving to a step that already has a recording stops, so nothing is recorded over. The arrow keys move between steps.
- **Leave a pause before and after the reading.** Each take is cut to its speech, with a short margin, so the pauses, and the click of the button, are cut away.
- **The timeline** shows the take with the part kept marked. When a word is cut or a noise is left in, drag an orange end; *Find the speech again* puts it back. Click in the kept part to play from there.
- **Every take is cleaned the same way**, so clips recorded on different days sound like one reading: the rumble below the voice is filtered out, the room's steady noise is turned down by 12 dB, the take is cut to its speech, it's brought to one loudness (-19 LUFS), and its peaks are held under -1.5 dB.
- **What to check is said.** A step's number has a `!` when its take clipped the microphone, has no speech in it, was recorded in a noisy room, or has speech that runs to its very start or end, and when the step has been edited since it was recorded. The rest need no listening to one by one.
- **The level** beside the microphone's name should reach the green band when you speak and stay out of the red.

Clips are MP3, about a third of a megabyte a minute, when the `soundfile` package is installed (`pip install soundfile`), and WAV, ten times that, when it isn't. The recorder needs nothing else that kiloJoule doesn't, and Edge, Chrome or Firefox.

**Save and build** writes each clip into a folder beside the walkthrough's file, named for it, adds the `![narration](…)` line to each step, and builds the page again:

```text
docs/walkthroughs/cooling-a-plate.md
docs/walkthroughs/cooling-a-plate/start-from-whats-asked.mp3
docs/walkthroughs/cooling-a-plate/get-the-coefficient-from-a-nusselt-number.mp3
docs/walkthroughs/cooling-a-plate/takes/        the takes as recorded; git leaves them out
```

### Changing it later

A recording belongs to its step, not to a place in the order. The `![narration](…)` line is in the step, so it goes where the step goes, and the take as recorded is filed under the clip's name.

- **One clip again.** Open the recorder, go to the step, **Start over**, **Save and build**. Only that clip is written; the others aren't touched. The takes as recorded are kept, so a clip can also be cut another way without recording it again.
- **Steps added, removed or moved.** Every other step keeps its recording. A new step has none until it's recorded; the page gives a step without one time to be read.
- **A step edited.** Its recording stays, whatever is changed: its text, its code, its heading. The recorder marks it, *This step has changed since it was recorded*, because the text is the captions: play it, and either **It still fits** or **Start over**.
- **A recording that lost its step.** A take not yet saved is known by its step's heading; change the heading before **Save and build** and it has no step. It's kept, and on a step with no recording the recorder offers it: *Recordings with no step now*, then **It's this step's**.

The file can be edited while the recorder is open: **Save and build** reads it again.

### Slides

The same recorder narrates a deck of slides, from its PDF, whatever made the deck:

```bash
python tools/record_narration.py "Lecture 1.1 - Heat Transfer and Thermodynamics.pdf"
```

It shows the slides one at a time with the recorder above them, and everything above holds, with *slide* for *step*. **Save and build** writes, beside the deck,

```text
Lecture 1.1 - ….pdf
Lecture 1.1 - … - narrated.html      the slides as a page that plays: one file
Lecture 1.1 - ….narration/           a clip for each slide recorded, and narration.json
Lecture 1.1 - ….narration/takes/     the takes as recorded
```

- **The narrated page** is a walkthrough whose steps are the slides: **Play** plays each slide's clip and moves on, **Listen** plays one, the arrow keys move between slides, and `#7` after its address opens it at slide 7. Each slide fits the window. It's one file, about 40 kB a slide and a third of a megabyte for each minute said.
- **A deck that changes.** A PDF's pages have no names, so `narration.json` keeps the words of each slide that was recorded, and when the deck is built again each recording goes to the slide most like the one it was made for, wherever that slide now is. A slide put in has no recording; the slides after it keep theirs. A slide edited keeps its recording and is marked as changed. A slide taken out, or rewritten past knowing, leaves its recording with no slide: kept, and offered on any slide without one.
- **A slide with no words**, a picture alone, is known by its picture, and only while the picture is the same.
- It needs the `pypdfium2` package, which reads the PDF (`pip install pypdfium2`).

**A deck's script.** A slide's words aren't what's said about it, so a deck can have a script: `script.md` in its `.narration` folder, with a `## ` heading for each slide, in the slides' order, and under each what's said with that slide.

```markdown
## 1. Title

This is lecture 1.1. It's about what heat transfer adds to thermodynamics.

## 2. Amount, rate and flux

Heat is an amount of energy. The heat rate is how fast it crosses a surface, …
```

- **The recorder shows it under the slide**, to read while recording.
- **It's the slide's captions** in the page that plays, under the slide, with a bar beside them while the slide's clip plays. Its math is set as a walkthrough's is.
- **The headings are for you.** The first heading is the first slide's, whatever it says. A slide that has nothing said with it keeps its heading, with nothing under it, so the ones after it stay in step.
- **A recording is of a slide and its script.** When either is edited after it was recorded, the recorder marks the slide as changed.
- A deck without a `script.md` has no captions, as before.

A walkthrough shown in a lecture is recorded by itself, as above, and its page and the deck's page are two pages.


A recording made some other way, with a phone or another program, can be put through the same cleaning by itself:

```bash
python tools/voice_cleanup.py take.wav -o clip.mp3
```

## Pictures

**In the text.** A picture named in the statement or in a step's text, as in any Markdown, goes inside the page with the rest. A picture that is a paragraph of its own in the statement, a sketch of the problem, sits beside the statement's text where the window is wide enough for both.

**A step's picture.** A picture on a line of its own in a step has a panel of its own, with its description as the panel's label:

```markdown
## Get the coefficient from a Nusselt number

![Worked by hand](hand/plate.png#to-27)

In convection, …
```

- **Hand work.** Write the solution on one page, in the order it's thought through, and save the page as a picture. In each step, `#to-N` after the picture's name shows its top N percent, so the page is uncovered a part at a time as the cell grows. What earlier steps showed is paler; what the step adds is at full strength. A step that uncovers no more than the one before, as when a tour keeps one figure up, shows it all at full strength. A step can also have a picture all its own, with no `#to-N`.
- **Beside the cell.** The picture and the cell have the left half, and what kiloJoule shows has the right, so the hand work and the typed work can be read against each other.
- **A tour.** [The tour of the VS Code extension](vscode-tour.md) is one. A walkthrough whose steps have pictures and no code is a guide to an interface, or an answer that is reasoned out on a figure: each step is its picture, with its text above. The picture has the full width, or less when that would make it taller than the window has room for. So is a step that comes before the cell has any lines.
- **Slides.** A walkthrough with no code at all is a set of slides: a step is its text, in larger type, with its picture if it has one, and no cell is shown. A page whose examples are run where it's written, a guide of these docs or a [theory page](formulas.md#theory-pages) of the formulas, plays this way as it is: its code blocks and the outputs under them are part of the text, and nothing is run. A callout's first line, `> [!note] Title`, is shown as its title.
- **PNG, JPEG, GIF, SVG and WebP** pictures are taken. A picture is inside the page once, however many steps show it. One 1600 pixels wide is enough for a panel, and the build says so when the pictures pass 2 MB.
- **In a notebook**, a picture on a line of its own in a step's Markdown cell does the same, whether it's a file or attached to the cell.

The GIF and the PDF have the pictures too.

## Colors

A walkthrough has kiloJoule's colors unless it names a theme. A Markdown file names one in its front matter:

```yaml
---
theme: forest
---
```

A course names one for all of its walkthroughs, notebooks' and Markdown files', in its [`kilojoule.toml`](settings.md):

```toml
[walkthrough]
theme = "forest"
typing = true     # false: what a step changes is there at once, not typed
```

![The same small walkthrough in the default colors and in each theme](_static/walkthrough-themes.webp)

These come with kiloJoule, and `kilojoule walkthrough --list-themes` lists them:

| Theme | Colors |
| --- | --- |
| `cobalt` | Bright blue, with black titles |
| `copper` | Burnt orange, with steel blue marks |
| `crimson` | Deep red, with slate blue marks |
| `forest` | Dark green, with ochre marks |
| `gold` | Black, with gold marks |
| `graphite` | Grays alone, for paper printed in black and white |
| `indigo` | Indigo, with coral marks |
| `midnight` | Navy, with sky blue marks and code in a dark panel |
| `plum` | Purple, with amber marks |
| `rose` | Rose, with blue-green marks |
| `sage` | Soft green, with sand for what changes |
| `slate` | Blue-gray, with orange marks: quiet, near the default |
| `teal` | Teal |
| `terminal` | Green, with code in a dark panel, as in a terminal |
| `walnut` | Brown, with sea green marks |

`--theme NAME` on the command line is used in place of the file's own and the course's, which is a quick way to try one.

### A theme of your own

A course that also teaches other programs can give each program's walkthroughs a look of their own, so a reader knows at a glance which one a page is about. A theme is a small CSS file. `theme: lab` is the file `themes/lab.css`, in a `themes` folder beside the walkthrough or in any folder above it, so one folder at the top of a course serves all of it. One with the name of a theme above is used in its place. Two colors are enough:

```css
:root {
  --accent: #0b6e6e;       /* the title, the buttons, the dots, a band across the top */
  --mark: #d9822b;         /* the bars beside new lines and beside what they show */
  --badge: "Lab software"; /* words after the title: color alone doesn't tell everyone */
}
```

The tints that mark what's new and what changed are worked out from those two. Any of them can be set instead:

| Set | For |
| --- | --- |
| `--on-accent` | the words on a filled button, white unless it says |
| `--new`, `--changed` | behind what a step adds, and behind what changes with it. Keep both pale: words are read on them. |
| `--code-paper`, `--code-ink`, `--code-quiet`, `--code-new`, `--code-flash` | the code's panel: its paper, its plain words, its quiet ones, a new line, and a new line as it arrives. A dark panel needs all five. |
| `--syntax` | the code's colors: the name of a [Pygments style](https://pygments.org/styles/), such as `github-dark` for a dark panel |

It's CSS, so a theme can go on to change anything else on the page, though two colors and a badge are usually all it takes to tell two programs apart. Give `--accent` a contrast of 4.5 to 1 with white, which the buttons' words need.

When there's no theme of the name given, the page is built with kiloJoule's colors and the build says so; nothing about it is in the page. After changing a theme, build its pages again: each page has its colors inside it.

## Other languages

Code is colored by its language. In a step's text or the statement, a code block says which it is, as in any Markdown:

````text
```bash
grep -c processor /proc/cpuinfo
```
````

A walkthrough written as a Markdown file can also develop code that isn't Python. Its front matter says the language, its code blocks have that word in place of `python`, with the same `setup`, `above`, `below` and `replace`, and a step shows what its author writes in an `output` block:

````text
---
language: cpp
theme: lab
---
# A blinking light

## Set the pin

```cpp
void setup() { pinMode(LED_BUILTIN, OUTPUT); }
```

## Print to the monitor

```cpp below void setup
void loop() { Serial.println(millis()); }
```
```output
1000
2000
```
````

**That code isn't run**, so what the page says it shows is only as right as the file. A step with no `output` gives its code the page's width.

The names are [Pygments'](https://pygments.org/languages/), which has several hundred languages. For one it hasn't, put `languages/NAME.py` beside the walkthrough or above it, as with themes, with a [Pygments lexer](https://pygments.org/docs/lexerdevelopment/) in it called `CustomLexer`. The file is Python and the build runs it, so use only files you trust. A language that isn't found leaves its code uncolored, and the build says so.

## Building

```bash
kilojoule walkthrough "Air Compressor.ipynb"      # beside it, or in its problem folder's Solution
kilojoule walkthrough lesson.md -o out --gif      # to a folder, with a GIF too
```

From Python, it's `kilojoule.walkthrough.build("lesson.md", "out", gif=True)`.

The cell at each step is run in a kernel of its own, as a notebook beside the walkthrough's file, run from the top, would give it. So a `kilojoule.toml` above the file applies to it, and a course's walkthroughs can name the course's profile in `kj.setup(...)`. A step that raises an error or warns stops the build and shows the cell. In a notebook a warning is said and the build goes on, and so is the error of a cell tagged `raises-exception`. Eight steps take a minute or two.

It writes, beside the walkthrough's file unless `-o` says where:

| File | Is | Use it |
| --- | --- | --- |
| `NAME.html` | the page above: every step, its styles and its script in one file, with MathJax and its fonts if it has equations. So it needs no internet. About 1 MB with equations, 0.1 MB without. | from a disk, on any web server, or in a frame, as this page does. `NAME.html#4` opens at step 4. |
| `NAME.gif` | with `--gif`, the steps as a GIF, each up long enough to read (about 0.5 MB), with a frame for each substep. In a step too tall for the picture, the panels are scrolled to what it adds. | where a script can't run: a README, a slide, an email |
| `NAME.pdf` | the steps a page each, with the givens on the first page and the walkthrough's name and the step's number on every one (about 0.3 MB). Its text is text, so it can be searched and copied. `--paper a4` makes it A4 in place of US Letter; `--no-pdf` leaves it out. | to print, to hand out, or to read and write on with a tablet |

The GIF and the PDF are made by Edge or Chrome, from the page, so one of them has to be on the computer that builds. `--browser PATH` names one that isn't found.

A step taller than a page runs on to the next, and the build says so. The last step of the walkthrough at the top does, with its list of sources; the others fit.

## The page

- **Back**, **Next**, the dots and the left and right arrow keys move between steps; Home and End go to the first and the last. **Play** moves on by itself, giving each step time to be read, or to be heard when it has a recording. Pressed again it holds its place, and goes on from there.
- **Contents** lists the steps, each with a small picture of itself, and goes to the one picked. Escape closes it.
- **While it plays, what a step changes is typed.** The new characters are typed into the cell, only the part of a line that differs when a line is replaced, and then the result arrives. It takes about a second at most, however much there is. A step reached with a button is there at once. `typing: off` in the front matter, or `typing = false` in the course's settings, leaves the typing out, and a computer set to reduce motion doesn't show it.
- A line that a step replaces is struck through above the one that takes its place, in that step alone.
- The lines a step adds are marked in the cell. A screen reader is told "added" before each.
- What those lines show is marked the same way in what kiloJoule shows, so the two can be matched by eye.
- What else isn't as it was a step earlier is marked in a second color: a line that has its numbers now, a name that joined the list of unknowns, what the solver found. When a step replaces a value, the numbers that follow from it are marked, each by itself. The label above the panel says which color is which, for the marks the step has. Nothing has to be written for either mark: the build sets each step's output beside the one before.
- An equation wider than its panel is drawn smaller, so that all of it shows. One that would be too small to read goes on over several lines instead, broken where [a notebook's PDF](exporting.md) breaks it: at its `=` signs, then between its terms and factors, and inside a fraction or a pair of brackets that's too wide by itself. In a window, the lines follow the window's width. A matrix isn't broken: a wide one is scrolled sideways, and is drawn as small as it takes in the PDF and the GIF.
- **A long statement folds away.** A statement of more than about 80 words, or one with a picture, has *The problem* above it: click it to fold the statement under the title and give the steps the window. Its math is set like the steps'.
- **A step opens at what it adds.** In a window of its own, the cell and what kiloJoule shows end at the window's foot and scroll inside themselves, and each step is scrolled to its new lines and to what they show. In a long cell, the new work is then in view with the text about it. In a frame that fits itself to the page, as on this page, the panels are as tall as what's in them.
- Without JavaScript the page is all the steps in order.

To put a walkthrough in a page of your own, use a frame: `<iframe class="kj-walkthrough" src="…/NAME.html">`. For the frame to fit each step's height, the page also needs the few lines of [walkthrough-frame.js](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/_static/walkthrough-frame.js), which these docs load on every page. The front page has the same walkthrough.

`NAME.html?play` starts playing when it's opened. `NAME.html?play&loop` plays over and over while it's in view, and stops for good when a reader presses a button, as on the front page. Its frame keeps the tallest step's height, so the page around it stays still. When one step is much longer than the rest, `&tall=1480` limits the height, in pixels: in a step past it, the panels are scrolled to what the step adds, and a reader can scroll them. It doesn't start by itself on a computer set to reduce motion.

## Not here yet

- A recording to show how narration sounds: the walkthrough above has none. A video of a narrated walkthrough, for where neither a page nor a silent picture will do; it needs ffmpeg.
- A recording of hand work as it's written, such as a tablet's screen recording, played with its step.
- A walkthrough with hand work to show it.
- Pages shaped for a slide: the PDF's are a sheet of paper's.
- Substeps and a script in a walkthrough written as a Markdown file, and lines that take the place of others in one made from a notebook.
- A tour of the JupyterLab extension, like the one of the VS Code extension.
