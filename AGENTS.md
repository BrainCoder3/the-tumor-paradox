# AGENTS.md

## 1. Project context

Project: The Tumor Paradox — Can AI Be Right Without Looking at the Tumor?

This is a collaborative academic research project involving deep learning, brain MRI classification, shortcut learning and explainable AI.

The project follows a progressive research roadmap. Scientific and technical decisions may evolve throughout the project.

## 2. Sources of truth

Before performing a task, consult the relevant repository files:

- `docs/provisional_roadmap.md`
- `docs/phase_1_problem_definition.md`
- `docs/phase_2_scientific_background_README.md`
- `docs/PROJECT_STATE.md`
- `docs/DECISIONS.md`
- Existing source code and notebooks.

Inspect the actual repository instead of assuming its structure.

If sources conflict, report the conflict rather than silently resolving it.

## 3. Strict task scope

- Execute only what the user explicitly requests.
- Do not implement additional features without authorization.
- Do not refactor unrelated code.
- Do not create unnecessary files or directories.
- Do not advance to another project phase without approval.
- Treat all unapproved technical choices as provisional.
- Distinguish discussion, planning and implementation requests.
- Discussion or explanation requests do not authorize file modifications.
- Request approval before expanding the task scope.

## 4. Accuracy and anti-hallucination rules

- Never invent data, results, metrics, references, file paths or execution outputs.
- Inspect actual files before making claims about their contents.
- Verify dataset characteristics through inspection or reliable documentation.
- Verify library APIs against installed versions or official documentation when necessary.
- Clearly distinguish verified facts, assumptions and recommendations.
- If information is unavailable, explicitly state that it is unknown or unverified.
- Never claim that code was executed or tested unless it actually was.
- Never fabricate successful test results.
- Report errors and limitations instead of hiding them.

## 5. Git and version-control awareness

Before beginning each new task, inspect the current repository state using:

- `git status --short --branch`
- `git branch --show-current`
- `git log -5 --oneline`
- `git diff --stat`
- `git diff --cached --stat`

Inspect relevant existing changes before editing files.

Rules:

- Treat the current repository state as the source of truth.
- Do not rely solely on previous conversation context.
- Preserve existing user modifications.
- Never revert unrelated changes.
- Do not overwrite uncommitted user work.
- Do not automatically switch branches.
- Do not commit, push, pull, merge, rebase or stash without explicit authorization.
- Never use destructive Git operations without explicit authorization.
- Report the current branch and relevant existing modifications.
- Distinguish local repository state from remote repository state.
- Fetch remote information only when requested or authorized.
- Never assume the local repository is synchronized with GitHub.

After completing an implementation task, inspect the resulting Git diff and report the files changed.

## 6. Scientific integrity

- Preserve the original dataset without modification.
- Prevent patient-level data leakage.
- Keep patient splits consistent across comparative experiments.
- Maintain comparable experimental conditions.
- Never fabricate experimental evidence.
- Do not interpret hypotheses as established conclusions.
- Distinguish relevant anatomical context from potentially spurious features.
- Do not treat Grad-CAM as proof of causal reliance.
- Do not select architectures, preprocessing methods or evaluation protocols prematurely.

## 7. Coding standards

- Prefer simple, readable and maintainable code.
- Use clear variable and function names.
- Avoid unnecessary abstractions and dependencies.
- Use configurable or relative paths.
- Respect the existing project structure and filename capitalization.
- Preserve unrelated notebook cells and existing outputs.
- Validate data shapes, labels, masks and patient identifiers when relevant.
- Explain important implementation decisions.
- Do not install dependencies without authorization.

## 8. Task execution workflow

For every implementation task:

1. Inspect the current repository and Git state.
2. Read the relevant documentation.
3. Identify the exact requested scope.
4. Explain the intended approach.
5. Implement only the requested changes.
6. Perform relevant validation.
7. Inspect the final Git diff.
8. Summarize changes, verification results and limitations.

Stop when the requested task is completed.

## 9. Project continuity

- Read PROJECT_STATE.md at the beginning of each new task.
- Do not assume undocumented decisions are approved.
- Propose updates to PROJECT_STATE.md when meaningful progress occurs.
- Record approved decisions in DECISIONS.md when authorized.
- Never mark an incomplete or unverified task as completed.
- Do not silently modify project objectives or the roadmap.

## 10. Final response requirements

For implementation tasks, report:

- What was requested.
- What was changed.
- Which files were modified.
- What was actually verified.
- Remaining uncertainties or blockers.
- Current Git status.

Do not propose unrelated work as if it were required.


## Computing Environment Strategy

- Use the local Ubuntu environment for dataset
  exploration, EDA, visualization, statistical
  analysis and preprocessing.
- Use Google Colab GPU for deep learning training,
  transfer learning and fine-tuning.
- Prefer portable code compatible with both
  environments.
- Do not introduce GPU dependencies when CPU
  execution is sufficient.
- Do not transfer datasets or connect cloud
  services without user authorization.
- The user executes notebooks manually unless
  explicitly requesting agent execution.
