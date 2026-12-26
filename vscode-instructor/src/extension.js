// @ts-check
// kiloJoule for instructors: building problems and assignments, publishing
// a course, and grading (roadmap feature 24, step 5). The students' extension
// (vscode/) does the work the two share
"use strict";

const vscode = require("vscode");
const { Build } = require("./build");
const { Course } = require("./course");
const { Grade } = require("./grade");
const { Subject, courseOrAssignment } = require("./subject");

/** What the students' extension must offer (`api` in its activate()) */
const API = 1;

/** @param {vscode.ExtensionContext} context */
async function activate(context) {
  const shared = await vscode.extensions.getExtension("johnfmaddox.kilojoule")?.activate();
  if (shared?.api !== API) {
    vscode.window.showErrorMessage("kiloJoule for Instructors needs "
      + (shared?.api > API ? "updating, to go with this kiloJoule extension." : "a newer kiloJoule extension: update that one."));
    return undefined;
  }
  const log = vscode.window.createOutputChannel("kiloJoule for Instructors", { log: true });
  // a Python of its own: looking a whole course over takes a second or two,
  // and the formulas shouldn't wait for it
  const kilojoule = new shared.Kilojoule(log);
  const subject = new Subject(shared.target);
  const kit = { ...shared, log, kilojoule, subject, memory: context.workspaceState };
  const build = new Build(kit);
  const course = new Course(kit);
  const grade = new Grade(kit); // its steps write files of their own
  build.view.beside = [course.view];
  course.view.beside = [build.view];
  build.done = () => course.changed(); // what's built is what's published
  course.done = () => build.view.refresh();
  const checker = new shared.Checker(courseOrAssignment, async (document) => {
    try {
      await kilojoule.start(document.uri);
      return await kilojoule.ask("settings.check", { path: document.uri.fsPath, text: document.getText() });
    } catch (error) {
      log.info(`settings.check: ${error?.message ?? error}`);
      return undefined;
    }
  });
  context.subscriptions.push(
    log, kilojoule, subject, build, course, grade, checker,
    subject.changed.event(() => {
      build.view.refresh();
      course.view.refresh();
      grade.view.refresh();
    }),
    vscode.workspace.onDidSaveNotebookDocument(() => {
      build.view.refresh();
      course.changed();
    }),
    vscode.workspace.onDidSaveTextDocument(({ uri }) => {
      if (/\.(md|toml|csv|txt)$/i.test(uri.fsPath)) grade.view.refresh();
      if (!/\.(md|toml)$/i.test(uri.fsPath)) return;
      build.view.refresh();
      course.changed();
    }),
  );
  return { build, course, grade, subject, kilojoule }; // for the tests
}

function deactivate() {}

module.exports = { activate, deactivate };
