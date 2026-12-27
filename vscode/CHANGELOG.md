# Changelog

## 0.6.0

- The Plots view: a fluid's property diagrams, the psychrometric chart, and a property of any substance or material against temperature, each drawn in the view from what you type and inserted as code; the Snippets view's plots are listed there too.
- The Properties view: find a fluid, an ideal gas, a liquid, a solid or a surface by its name, formula or CAS number, look up a state of it in the view, and insert the line that loads its properties or a lookup at the state you typed.
- The Figures view: a picture of each part of a schematic or a cycle diagram. Insert one as a figure in a new cell, or add the part alone to a figure you've started.
- Code inserted in a cell that isn't finished no longer repeats the cell's own imports.
- `kilojoule.docs.inEditor`: turn it on to read a formula's **Docs** page in a tab beside the notebook, not in your browser.
- The Homework view's steps run as the one `kilojoule` command kiloJoule 0.7 has for all of them: `python -m kilojoule homework check`, where it was `python -m kilojoule.homework check`.
- `kilojoule.homework.show`: turn it off to leave the Homework view out, where there's nothing to check or turn in, such as an exam taken on a server.
- A formula's new cell starts with `%%kilojoule`, the cell magic's new name (it was `%%showcalc`). The setting that turns the line off is now `kilojoule.insert.magic` (it was `kilojoule.insert.showcalc`).

## 0.5.0

- Shares its step lists and file checks with a second extension, kiloJoule for Instructors, which needs this version.
- A grading folder's `grading.toml` is checked, completed and colored like the other settings files.

## 0.4.0

- The Settings view: the profile and settings a notebook uses, the `kilojoule.toml` files they come from, and what's wrong with those files. Click a line to go to it.
- `kilojoule.toml`, `bank.toml` and `problem.toml` are checked as they're edited, with the sections, settings and values that can go at the cursor, what each is for, and colors.
- A notebook hidden behind another tab is still the one in use.
- The Homework view opens the page to turn the files in on, such as the assignment's on Canvas, when the course says where.

## 0.3.0

- The Homework view: set up a course's software, get its latest files, check a notebook's answers, add hand work, and make the files to turn in, for one notebook or a whole assignment. What's made, a PDF or a page, is the course's choice. Each step runs in the terminal and says whether it's done or out of date; **Run all** runs those that aren't.

## 0.2.0

- The Snippets view: code to start from (plots, property diagrams, tables, solver and optimizer cells), with what each gives, inserted with its imports and, if you like, example data. A course's own are listed too.
- Opening a view in a window no longer loses track of the notebook to insert into.

## 0.1.0

- The Formulas view: search, narrow, read and insert kiloJoule's formulas, in the side bar, a tab or a window.
