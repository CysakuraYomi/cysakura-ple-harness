# cysakura-ple

Agent harness entry for the Kaggle competition
"Google - Agent Harness on Physical-Engineering's Last Exam" (PLE),
by Cysakura.

- Model: `google-cloud/gemini-4-neon` at `xhigh` reasoning effort.
  `serve.py` lowers the effort to what the declared model accepts (for
  example `high` for Gemini 3.8 Flash).
- Harness: Hermes Agent (pinned v0.22.2) wrapped by `serve.py`, with the
  task container exposed through the `task_env` terminal backend and task
  MCP servers proxied in. A short preamble is prepended to every task: hard
  constraints first, an early complete package, one final check, and the time
  left.
- `vision.py` adds a `view_image` tool: the declared model reads an image or a
  PDF page once and answers in text, so images do not stay in the history.
- If Hermes exits early, a new process resumes from the files in the container
  (up to twice). If that fails, the task reports an error.
- Each task is limited to 270 minutes (`TASK_TIME_LIMIT_MIN`).
- `.github/workflows/dev-eval.yml` runs dev tasks one per job and commits their
  artifacts together. Started again, it skips the tasks already finished by
  the same harness files and model.
- Dev artifacts in `artifacts/` are produced by `eval/run.py` from the
  official kit (google-research/ple). Local artifact generation may use a
  personal-subscription/free-tier model endpoint as the competition rules
  allow; the submitted `model_api` is the Google-sponsored model above, and
  the local model/judge setup is disclosed in the Writeup.

Based on the official `hermes-opus` sample submission (Apache-2.0).
