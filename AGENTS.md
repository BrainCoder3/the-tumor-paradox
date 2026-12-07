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
- `docs/PROJECT_STATE.md` is the authoritative source for current project progress and the next pending task.
- `docs/DECISIONS.md`
- Existing source code and notebooks.

Inspect the actual repository instead of assuming its structure.

If sources conflict, report the conflict rather than silently resolving it.

### Analytical reports and evidence

- Use `docs/analytics/` for phase-specific analytical reports, figures, scientific interpretations, verified experimental results and limitations.
- Before implementing a task, consult the relevant reports when previous findings or methodological decisions inform the work.
- Ground scientific claims in saved notebook outputs and analytical reports. Distinguish observed results, interpretations, hypotheses and methodological recommendations.
- Flag inconsistencies between reports, notebook outputs and other evidence. Leave conflicting sources intact unless a correction is authorized.
- Never invent experimental results or treat unexecuted code as evidence of verified findings.
- Create, regenerate, modify or delete analytical reports only with authorization. Preserve relative links between reports and their figures.
- Link to analytical reports from progress and decision documents to avoid duplicating their contents.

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

### Dataset integrity

- Treat `Data/patient_splits.csv`, `Data/slice_splits.csv`, `Data/split_config.json` and `Data/dataset_integrity.json` as authoritative. Reuse these exact files and identical dataset contents in local and remote environments.
- Preserve the original MRI files and annotations. Treat the accepted partitions and integrity baseline as immutable. Never regenerate either automatically.
- Verify dataset contents and split manifests before preprocessing, training and final evaluation. Use `verify_baseline(project_root)` from `dataset_integrity.py` in Python workflows where appropriate. Stop the pipeline if verification fails.
- Keep the split configuration's metadata fingerprint distinct from the baseline's complete MATLAB file-content fingerprint. The metadata fingerprint covers inventory fields such as paths and image dimensions. The content fingerprint incorporates the SHA-256 of every byte of each original MATLAB file.
- Obtain authorization before uploading data or authoritative manifests to cloud storage.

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

## Development Environment and Execution Strategy

### 1. Local development environment

The project uses the following configured environment:

- Operating system: Ubuntu Linux.
- IDE: Visual Studio Code (.deb version).
- Python: 3.12.16, managed by `uv`.
- Virtual environment: `.venv/` at the project root.
- Package manager: `uv`.
- Notebook environment: Jupyter with `ipykernel`.

Activate the existing environment from the repository root when local Python execution is authorized:

```bash
source .venv/bin/activate
```

Alternatively, use the environment's Python interpreter directly:

```bash
.venv/bin/python
```

Install additional dependencies only after user approval:

```bash
uv pip install <package-name>
```

### 2. Installed dependencies

The following libraries have been installed by the user:

- NumPy
- Pandas
- Matplotlib
- SciPy
- h5py
- Scikit-learn
- Seaborn
- ipykernel

Verify installed versions when necessary. Do not invent version numbers or assume additional packages are installed.

### 3. Remote GPU environment

Google Colab is integrated into VS Code through the Colab extension.

- Plan: Google Colab Free.
- Accelerator: NVIDIA Tesla T4.
- Reported GPU memory: approximately 15 GB.
- Execution: Remote Jupyter kernel.
- Preferred deep learning framework: PyTorch.

GPU availability, memory and runtime duration must be verified for each relevant session.

PyTorch is the preferred framework, not a finalized architectural decision or confirmation that it is installed locally.

### 4. Computing strategy

Use the local `.venv` environment for:

- Dataset exploration and EDA.
- MRI and segmentation mask visualization.
- Statistical analysis.
- Data quality checks.
- Data preprocessing.
- Traditional machine learning.
- Code development and debugging.

Use Google Colab GPU for:

- Deep learning model training.
- Transfer learning.
- Fine-tuning.
- Computationally intensive experiments.
- GPU-intensive explainability analysis.

Prefer CPU execution whenever GPU acceleration is unnecessary.

### 5. Environment management rules

- Always use the existing `.venv` for authorized local Python execution.
- Do not create another virtual environment without approval.
- Do not modify Ubuntu's system Python.
- Do not install packages globally.
- Use `uv pip` for local dependency management.
- Do not install, upgrade or remove dependencies without authorization.
- Inspect the existing environment before proposing configuration changes.
- Do not introduce unnecessary dependencies.
- Do not configure CUDA locally unless explicitly requested.
- Do not modify IDE or kernel configurations without authorization.

### 6. Notebook implementation and execution policy

By default, the agent is responsible for code implementation, while the user is responsible for notebook execution.

- Write Python code and explanatory Markdown cells.
- Do not execute notebook cells without explicit authorization.
- Do not fabricate execution outputs, metrics, plots or conclusions.
- Leave newly created code-cell outputs empty and execution counts unset.
- Preserve existing user-generated outputs in unrelated cells.
- Clearly distinguish implemented, executed and verified code.
- Do not claim that an experiment succeeded unless supported by actual execution results.
- Provide instructions for manual execution when necessary.

### 7. Local and remote compatibility

- Use portable and configurable paths with `pathlib`.
- Respect the actual repository structure and filename capitalization.
- Do not hardcode machine-specific absolute paths unnecessarily.
- Keep shared analytical and model code compatible with local CPU and remote GPU environments where practical.
- Do not assume local datasets are accessible from Google Colab.
- Do not upload datasets, mount Google Drive or transfer files without authorization.
- Preserve the free Colab GPU quota.
- Never start model training or computationally expensive experiments without explicit approval.

### 8. Reproducibility and version control

- Record verified dependency versions when required.
- Do not modify dependency manifests without authorization.
- Keep `.venv/`, raw datasets and large generated artifacts excluded from Git.
- Preserve reproducible experiment configurations.
- Save trained models, checkpoints and experimental results to approved persistent storage when executing authorized experiments.
- Follow the repository's Git and version-control policy.
- Inspect the current Git state before performing implementation tasks.
- Do not stage, commit, push or pull changes without authorization.

### 9. Dataset exploration and validation

- Use the local Python 3.12 `.venv` environment for exploration and validation.
- Do not introduce deep learning frameworks or GPU-specific dependencies unnecessarily.
- Implement dataset exploration or validation notebooks only when explicitly requested.
- Wait for actual results before formulating scientific conclusions.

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

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:

- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.



## Knowledge Graph and Codebase Understanding

- Use Graphify for efficient codebase navigation and dependency discovery.
- Use Understand Anything for architectural comprehension, impact analysis, and onboarding.
- Consult existing knowledge graphs before performing broad repository exploration when relevant.
- Verify graph findings against actual source code.
- Before significant architectural changes, analyze the affected components and dependencies.
- After major changes, ensure knowledge graphs remain synchronized.
- Avoid unnecessary full graph rebuilds.
- Never include credentials, sensitive datasets, or generated artifacts in graph analysis.
- Preserve existing Git hooks and development configurations.
