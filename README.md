# cysakura-ple

Agent harness entry for the Kaggle competition
"Google - Agent Harness on Physical-Engineering's Last Exam" (PLE),
by Cysakura.

- Model: `google-cloud/gemini-4-neon` at `xhigh` reasoning effort.
- Harness: Hermes Agent (pinned v0.22.2) wrapped by `serve.py`, with the
  task container exposed through the `task_env` terminal backend and task
  MCP servers proxied in. An engineering operating-guidance preamble
  (deliverable inventory, source reconciliation, independent recomputation,
  early complete package, pre-issue verification, time budgeting) is prepended
  to every task instruction.
- Dev artifacts in `artifacts/` are produced by `eval/run.py` from the
  official kit (google-research/ple). Local artifact generation may use a
  personal-subscription/free-tier model endpoint as the competition rules
  allow; the submitted `model_api` is the Google-sponsored model above, and
  the local model/judge setup is disclosed in the Writeup.

Based on the official `hermes-opus` sample submission (Apache-2.0).
