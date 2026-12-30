# SPDX-License-Identifier: Apache-2.0

"""Picks the dev tasks that dev-eval.yml still has to run.

Run from the kit's folder, whose `kit` package it uses, after submission.yaml
has been given the model of the run:

    python <entry>/.github/scripts/plan_tasks.py <entry>

Reads TASKS (comma-separated ids, or "all") and RESUME ("true" skips tasks done
already) from the environment, and writes `tasks` (a JSON list) and `count` to
$GITHUB_OUTPUT.

A task is done when artifacts/ holds a run of it that ended normally and was
made by exactly these harness files and this model, going by the digest that the
kit records in manifest.json. Anything else runs again, so artifacts of two
harness versions are never mixed without notice.
"""

import json
import os
import pathlib
import sys

sys.path.insert(0, os.getcwd())
from kit import artifacts  # pylint: disable=g-import-not-at-top
from kit import export  # pylint: disable=g-import-not-at-top
from kit import spec  # pylint: disable=g-import-not-at-top


def wanted_tasks(text: str, known: list[str]) -> list[str]:
  """Returns the task ids named in `text`, without repeats.

  Args:
    text: Comma-separated ids, or "all".
    known: The dev set's task ids.

  Returns:
    The ids to consider, in the order given.

  Raises:
    SystemExit: If `text` names no task or an unknown one.
  """
  if text.strip() == "all":
    return known
  ids = list(dict.fromkeys(t.strip() for t in text.split(",") if t.strip()))
  unknown = [t for t in ids if t not in known]
  if unknown or not ids:
    sys.exit(f"not dev task ids: {', '.join(unknown) or '(none given)'}")
  return ids


def done_tasks(manifest: dict, digest: str) -> set[str]:
  """Returns the tasks whose artifacts were made by the harness `digest`."""
  return {
      task
      for task, row in manifest.get("tasks", {}).items()
      if isinstance(row, dict)
      and row.get("ended") == "ok"
      and row.get("tree") == digest
  }


def main() -> None:
    """Writes the list of tasks to run to $GITHUB_OUTPUT."""
    entry = pathlib.Path(sys.argv[1]).resolve()
    model = spec.load(entry).model.api  # stops here on a bad submission.yaml
    dev = artifacts.load_dev_set(artifacts.DEV_SET_FILE)
    tasks = wanted_tasks(os.environ["TASKS"], list(dev))
    done = set()
    if os.environ.get("RESUME") == "true":
        digest = artifacts.harness_tree(artifacts.worktree_entries(entry) or [])
        done = done_tasks(
            export.read_manifest(entry / artifacts.ROOT) or {}, digest
        )
    todo = [t for t in tasks if t not in done]
    print(f"model {model}")
    print(f"done already: {', '.join(t for t in tasks if t in done) or 'none'}")
    print(f"to run: {', '.join(todo) or 'none'}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"tasks={json.dumps(todo)}\ncount={len(todo)}\n")


if __name__ == "__main__":
    main()
