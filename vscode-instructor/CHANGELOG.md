# Changelog

## 0.2.0

- The Grade view: from scans and notebooks to a marked PDF for each student, in steps that say whether they're done or out of date.
- A problem that's only for exams (`kind = ["exam"]` in its `problem.toml`) is built without answer checks for students. It needs kiloJoule 0.7.
- Combining each student's work makes several PDFs at once.
- `grading.toml` is checked as it's edited, with the kiloJoule extension's completion.
- Steps run as the one `kilojoule` command kiloJoule 0.7 has for all of them, as the docs write them: `kilojoule assignments build`, `kilojoule course build`, `kilojoule grading sort`.

## 0.1.0

- The Build view: a problem's student version, worksheet and solution, its versions, and the assignments it's in, each with whether it's out of date.
- The Course view: build what's out of date, see what would be published, publish, and push to the students.
- Course and assignment files are checked as they're edited.
