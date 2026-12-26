# kiloJoule for Instructors

Build what students and graders get from one notebook, publish a course's files, and grade what comes back, without typing the commands. It adds to the [kiloJoule extension](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/editor.md), which it needs.

## Build

The **Build** view is about the notebook or assignment file you used last.

- **This problem:** builds the student version, worksheet, solution, rubric and answers of a [problem folder](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/assignments.md#problem-folders), and says whether they're up to date, and why not. What the build found to check is listed under it.
- **Versions:** builds the ones there are again, or makes another with new values.
- **The assignment:** each assignment that lists the problem, with its problems' states, its own build, and numbered copies for a class list.

## Course

The **Course** view follows a [course file](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/course-files.md).

- **Build what's out of date:** everything the course file lists that isn't built, or whose files have changed since. Each is also listed by itself.
- **See what would be published:** on a date you choose. Nothing is written.
- **Publish:** asks first, with how many files it would add, update and remove. It writes to the copy of the students' repository on your computer.
- **Push to the students:** asks first, then sends that copy to the web.
- **Coming up:** what's released later, and when.

Mistakes in course and assignment files, such as a folder that isn't there or a date that can't be read, are underlined as you edit.

## Grade

The **Grade** view follows a [grading folder](https://github.com/johnfmaddox/kilojoule/blob/devel/docs/grading.md), which you make with its **+** button and keep apart from the course's files.

- **Get it ready:** sort scanned worksheets by their codes, run the notebooks, make a score sheet, score the answers that are correct, and build a PDF for each problem with the whole class's work on it.
- **Mark:** open the packets and the score sheet, and see how many students are finished.
- **Give it back:** a scored rubric and marked work in one PDF for each student, and everyone's totals.

Exams printed as numbered copies are graded without names. Work that comes in late is added, and packets with marks on them are never built again. Checking a notebook runs the student's code on your computer.

## How it works

Each step is one of kiloJoule's own commands, run in the terminal, so you see what it does and can type it yourself: `python -m kilojoule.assignments build`, `python -m kilojoule.course build` or `publish`, and `python -m kilojoule.grading`. **Run all**, on a heading, does the steps that are out of date, and stops at one that fails.

It uses the same Python as the kiloJoule extension. Building PDFs needs LaTeX, scored rubrics need [pandoc](https://pandoc.org/installing.html), grading needs `pip install "kilojoule[grading,scan]"`, and publishing needs [git](https://git-scm.com/downloads).
