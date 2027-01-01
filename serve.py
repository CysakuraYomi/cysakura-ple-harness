# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hermes agent harness that runs one `hermes chat` process per task.

The `task_env` plugin runs Hermes terminal commands in the task container, and
Hermes file tools operate through that terminal. The task's MCP servers are
reached through the local relay, which also serves the `view_image` tool
(`vision.py`). A Hermes process that dies early is followed by another that
picks up the files left in the container; if that fails too, the task ends with
an error rather than with a made-up answer.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
from typing import Any
import urllib.parse

import taskbridge
import vision

HERE = pathlib.Path(__file__).resolve().parent
HERMES = "/opt/harness/venv/bin/hermes"
# hermes's own default turn cap: the task's time limit is what ends a run
MAX_TURNS = 500
# Caps the time spent on one task, below the evaluator's own limit
TIME_LIMIT_ENV = "TASK_TIME_LIMIT_MIN"
# Hermes processes per task: the first, and the ones that resume its work
MAX_RUNS = 3
# waits before each resume, so that a rate limit or an outage can pass
RESUME_WAIT_SEC = (30, 120)
# with less time than this left, a resumed run could not improve anything
MIN_RESUME_SEC = 900

GUIDANCE = """\
# Operating guidance (read first, then the task below)

Graded: the deliverable files at the exact paths the task names, and your final
message where the task says so.

1. Package first. A run can be cut off without warning, by a model quota or by
   the time limit. Cut off with no package, it scores 0; an imperfect early
   package earns credit. So within your first 15 or so tool calls, and BEFORE
   reading the whole project in depth:
   - list the files, and read the task's deliverable list and any templates;
   - write a COMPLETE skeleton package in the final format at the exact
     deliverable path: every required file present under its required name,
     templates copied and filled with the best values you have so far, and
     zipped if the task asks for a zip;
   - list in {notes} which values are still provisional.
   Then improve it in place, and rebuild the zip after every round of
   improvement, so that the deliverable path always holds your best complete
   version. Never leave a required file missing, empty or in a scratch
   location. Replace every provisional value before you finish, or name it as
   open in the deliverable and in your final message.
2. Hard constraints next. Extract from the task and the project files every
   requirement whose violation makes the work unsafe, infeasible, non-compliant
   or unreadable to a checker: code limits, capacities, clearances, required
   files, names, schemas, units. Keep them as a checklist in {notes},
   with the source of each. One broken hard constraint outweighs any gain in
   cost or polish, so satisfy all of them before you optimize anything.
3. Read the sources (drawings, specs, spreadsheets, emails, MCP tools) instead
   of assuming. Where they conflict, decide which governs and say so in the
   deliverable. {viewing}
4. Spend tokens carefully: everything you print is sent again with every later
   model call and uses up the quota.
   - Batch reads: one command or script that prints a compact digest of many
     files, not many exploratory calls.
   - Print only what you need: search with grep, take the sheets, columns,
     layers or pages that matter, and cap long output with head. Never dump a
     whole spreadsheet, DXF or PDF into the conversation.
   - Write each finding, with its source, into {notes} as you go,
     and consult that file instead of reading a source again.
   This limits what you print, not what you check: still open every source that
   can govern the work.
5. Compute with scripts, and get the governing numbers right: a complete
   package with wrong numbers scores no more than no package. State method,
   inputs with units, and references for the numbers that matter.
   - Keep a governing-values table in {notes}: every number that decides
     pass or fail, with its source, units, sign or direction convention,
     and which load case, combination or direction governs and why.
   - Run closure checks where they apply: reactions sum to the applied
     load, totals cross-foot, capacity meets demand with the margin
     stated. A failed closure check means an input or a formula is wrong;
     find it, do not paper over it.
   - In spreadsheet deliverables, leave live formulas in the cells where
     the template expects calculation, not pasted values; and make every
     number in a report or memo match the workbook's computed cells
     exactly, audited by reading the workbook back with a script.
   - Before polishing prose or formatting, spend the effort on the
     governing calculation: load path, tributary areas, distribution
     factors, code factors. Polish on wrong numbers earns nothing.
6. Do one final check, once the package is complete: unzip the final zip
   into a scratch directory and verify its file list against the
   deliverable inventory (names, count, none empty); reopen every
   deliverable as its reader would; test it against each checklist item;
   recompute the governing results by a second route and confirm the
   deliverable carries those values; grep the deliverables for TBD, TODO,
   placeholder or XXX and replace anything found. Fix what fails, recheck
   only what you changed, then finish. Do not start another full review.
7. Finish with a message that states what you delivered and where, the key
   results, and anything left open.

{clock}
{resumed}---

"""
NOTES = "/tmp/ple-notes/checklist.md"
VIEWING = (
    "Look at drawings, scans and charts with the\n   `view_image` tool; its"
    " name may carry an MCP prefix."
)
RESUMED = """\

# This is a resumed run

An earlier run on this task was cut off. Its files are still in place. Read
{notes} if it exists and inspect the deliverables before doing anything, keep
what is sound, and complete the rest. Your final message must cover the whole
package, not only what you add now.
{quota}
"""
# added to RESUMED when the earlier run ended on a rate limit or spent quota
RESUMED_QUOTA = """\

The earlier run was stopped by the model's quota (HTTP 429), and this one may be
too. So FIRST, before any new reading of the project files, write or refresh the
complete package at the exact deliverable path, zipped if the task asks for a
zip, from {notes} and the files already on disk. One call to
see what is there is enough to start. Only then read what is still missing, in
small batches, and update the package after each one.
"""
QUOTA_ERROR = re.compile(
    r"\b429\b|quota|rate.?limit|resource.?exhausted", re.IGNORECASE
)

# hermes is told to wrap up this long before the limit: at max effort one model
# call can take minutes
BUDGET_MARGIN_SEC = 600
STOP_BEFORE_SEC = 60
# Claude models come with an Anthropic endpoint (ANTHROPIC_BASE_URL) and use
# hermes's Anthropic provider. Any other model uses an OpenAI-compatible
# provider on MODEL_BASE_URL, defined in config.yaml under this name.
OPENAI_PROVIDER = "task-model"
OPENAI_KEY_ENV = "TASK_MODEL_API_KEY"
# thinking_patch.py makes hermes send Claude's earlier signed thinking back to
# the endpoint this variable names (otherwise hermes strips it for any endpoint
# but Anthropic's own)
NATIVE_THINKING_ENV = "HERMES_NATIVE_THINKING_BASE_URL"
# request timeout of hermes's side calls (the compressor's summary, image
# descriptions), and how long the summary may stream nothing: at max effort it
# can think for minutes before its first token
AUX_TIMEOUT_SEC = 1800
# Request timeout and stream-idle timeout for model calls, raised from hermes's
# defaults (1800 s and 90 to 180 s) so a max-effort reply that thinks silently
# for minutes is not cut off. They are set both in the provider config and in
# the environment, which some hermes code paths read instead.
REQUEST_TIMEOUT_SEC = 3600
STREAM_IDLE_SEC = 1800
TIMEOUTS = {
    "request_timeout_seconds": REQUEST_TIMEOUT_SEC,
    "stale_timeout_seconds": STREAM_IDLE_SEC,
}
TIMEOUT_ENV = {
    "HERMES_API_TIMEOUT": str(REQUEST_TIMEOUT_SEC),
    "HERMES_STREAM_STALE_TIMEOUT": str(STREAM_IDLE_SEC),
    "HERMES_API_CALL_STALE_TIMEOUT": str(STREAM_IDLE_SEC),
    "HERMES_STREAM_READ_TIMEOUT": str(STREAM_IDLE_SEC),
}
# Claude's context window, which the compressor's summary call is told (any
# other model's window hermes looks up itself)
CLAUDE_CONTEXT = 1_000_000
# turns a delegated subagent may take (hermes's default is 250)
DELEGATE_MAX_ITERATIONS = 50
# Reasoning levels, lowest first, and the highest one each model accepts
# (docs/models.md of the kit); every other model stops at high, Gemini 3.8 Flash
# among them. REASONING_EFFORT can ask for less, never for more.
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
HIGHEST_EFFORT = (
    ("claude", "max"),
    ("glm", "max"),
    ("gemini-4-neon", "xhigh"),
    ("gemini-4-hydrogen", "xhigh"),
    ("gemini-helium", "xhigh"),
)
# Flash and Flash-Lite called with one's own AI Studio key (`gemini/<model>`,
# local runs only) stop at medium: thinking tokens use up the free tier's quota,
# and a run that hits it can end with no deliverable. The kit strips the
# provider from MODEL_NAME, so MODEL_API is what tells these runs from
# google-cloud/ ones, which keep the levels above.
LOCAL_FLASH = re.compile(r"gemini/.*flash", re.IGNORECASE)
LOCAL_FLASH_EFFORT = "medium"
# Limits on the Hermes output kept to explain a failed run: characters per
# logged line, characters quoted in the failure reason, and, for each kind of
# line, how many are logged per process and how many are remembered
LOG_CHARS = 2000
WHY_CHARS = 500
MAX_LOGGED = 50
KEPT_LINES = 20
# Toolsets switched off: they need the internet, a display or a person, keep
# state between runs, or are not needed for one task in a container.
DISABLED_TOOLSETS = [
    "web",
    "search",
    "x_search",
    "browser",
    "vision",
    "video",
    "image_gen",
    "video_gen",
    "tts",
    "memory",
    "session_search",
    "cronjob",
    "clarify",
    "code_execution",
    "computer_use",
    "kanban",
    "connections",
]


def reasoning_effort() -> str:
  """Returns the reasoning level hermes asks the task's model for.

  Returns:
    `REASONING_EFFORT`, lowered to the highest level the model accepts; that
    level itself if the variable is unset or names no level.
  """
  model = os.environ.get("MODEL_NAME", "").lower()
  highest = next(
      (level for name, level in HIGHEST_EFFORT if name in model), "high"
  )
  if LOCAL_FLASH.match(os.environ.get("MODEL_API", "").strip()):
    highest = min(highest, LOCAL_FLASH_EFFORT, key=EFFORTS.index)
  asked = os.environ.get("REASONING_EFFORT", "").strip().lower()
  if asked not in EFFORTS:
    return highest
  return min(asked, highest, key=EFFORTS.index)


def limit_time(session: taskbridge.Session) -> None:
  """Moves the session's deadline up to `TASK_TIME_LIMIT_MIN` from now.

  Args:
    session: The task session, which has just started.
  """
  minutes = taskbridge.positive_int(os.environ.get(TIME_LIMIT_ENV), 0)
  if minutes:
    own = time.monotonic() + minutes * 60
    session.deadline = (
        own if session.deadline is None else min(session.deadline, own)
    )


async def clock_note(session: taskbridge.Session) -> str:
  """Tells the agent how long it has, and how to ask again later.

  Args:
    session: The active task session.

  Returns:
    The guidance's paragraph on time, or "" when the task is untimed.
  """
  left = session.time_left()
  if left is None:
    return ""
  usable = max(left - STOP_BEFORE_SEC, 0)
  note = (
      f"Time: you have about {usable / 60:.0f} minutes from now, and are cut off"
      " after that. The\nskeleton package comes first (item 1);"
      f" have the real one complete within {usable * 0.6 / 60:.0f} minutes."
  )
  try:
    result = await session.exec("date +%s", 30)
    end = int(result.get("output") or "") + int(usable)
  except (taskbridge.TaskError, ValueError):
    return note + "\n"
  return (
      f"{note} Minutes left at any moment:\n"
      f"`echo $(( ({end} - $(date +%s)) / 60 ))`. Check it before long steps.\n"
  )


def hit_quota(done: taskbridge.Finished, events: Events) -> bool:
  """Returns whether a failed run's output mentions a 429 or a spent quota.

  Args:
    done: How the Hermes process ended.
    events: The events it printed.
  """
  said = (*events.errors, *events.plain, events.failure, done.stderr)
  return any(QUOTA_ERROR.search(text) for text in said)


async def task_prompt(
    session: taskbridge.Session, resumed: bool, quota: bool = False
) -> str:
  """Returns the guidance for this run followed by the task, verbatim.

  Args:
    session: The active task session.
    resumed: Whether an earlier Hermes process on this task was cut off.
    quota: Whether a rate limit or a spent quota is what cut it off.

  Returns:
    The query passed to Hermes.
  """
  extra = RESUMED_QUOTA.format(notes=NOTES) if quota else ""
  guidance = GUIDANCE.format(
      notes=NOTES,
      viewing=VIEWING if vision.supported(os.environ["MODEL_NAME"]) else "",
      clock=await clock_note(session),
      resumed=RESUMED.format(notes=NOTES, quota=extra) if resumed else "",
  )
  return guidance + session.instruction


def run_budget(left: float) -> int:
  """Computes the time budget in seconds passed to Hermes.

  Hermes emits a wrap-up notice at 80% of `--run-budget`. Dividing the desired
  wrap-up time by 0.8 triggers that notice `BUDGET_MARGIN_SEC` (or 40% of
  remaining time on short tasks) before the deadline, ahead of `run_process`
  stopping Hermes at `STOP_BEFORE_SEC`.

  Args:
    left: Remaining task time in seconds.

  Returns:
    The time budget in seconds (at least 1).
  """
  wrap_up = taskbridge.time_share(left, BUDGET_MARGIN_SEC, fraction=0.4)
  return max(1, int(wrap_up / 0.8))


def model_provider() -> tuple[str, dict[str, Any], dict[str, str]]:
  """Returns the Hermes provider, its config entries, and its environment.

  Returns:
    A tuple of `(provider_name, config_dict, env_dict)` for the task's model.
    `config_dict` names the model and the provider with its `TIMEOUTS`.
    `env_dict` holds the API key under `OPENAI_KEY_ENV` and, for Claude,
    the endpoint whose thinking is sent back under `NATIVE_THINKING_ENV`.
  """
  name = os.environ["MODEL_NAME"]
  # the key of the OpenAI-compatible endpoint, which `summary_route` uses too
  env = {OPENAI_KEY_ENV: os.environ.get("MODEL_API_KEY", "")}
  if os.environ.get("ANTHROPIC_BASE_URL"):
    env[NATIVE_THINKING_ENV] = os.environ["ANTHROPIC_BASE_URL"]
    config = {"model": name, "providers": {"anthropic": TIMEOUTS}}
    return "anthropic", config, env
  entry = {
      "base_url": os.environ["MODEL_BASE_URL"],
      "key_env": OPENAI_KEY_ENV,
      "api_mode": "chat_completions",
      **TIMEOUTS,
  }
  return (
      OPENAI_PROVIDER,
      {
          "model": {"default": name, "provider": OPENAI_PROVIDER},
          "providers": {OPENAI_PROVIDER: entry},
      },
      env,
  )


def summary_route() -> dict[str, Any]:
  """Builds the configuration for Hermes's context-compaction summary calls.

  Hermes summarizes older turns via a side call, but its Anthropic helper
  rejects non-Anthropic URLs (such as the evaluation gateway) and drops turns
  without summarizing. Routing compaction through the OpenAI-compatible
  endpoint (`MODEL_BASE_URL`) avoids this check. For Claude, `context_length` is
  also set explicitly so Hermes does not fall back to a smaller guess.

  Returns:
    The `auxiliary.compression` entry of `config.yaml`.
  """
  route = {
      "provider": "custom",
      "model": os.environ["MODEL_NAME"],
      "base_url": os.environ["MODEL_BASE_URL"],
      "key_env": OPENAI_KEY_ENV,
      "timeout": AUX_TIMEOUT_SEC,
      "no_progress_timeout": AUX_TIMEOUT_SEC,
  }
  if os.environ.get("ANTHROPIC_BASE_URL"):
    route["context_length"] = CLAUDE_CONTEXT
  return route


def hermes_config(
    session: taskbridge.Session,
    relay: vision.ViewerRelay,
    model: dict[str, Any],
) -> dict[str, Any]:
  """Builds the Hermes `config.yaml` dictionary for a task session.

  Args:
    session: The active task session.
    relay: The local HTTP relay for the task container.
    model: Model configuration entries from `model_provider`.

  Returns:
    The configuration dictionary to serialize as `config.yaml`.
  """
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"])} for s in session.mcp_servers
  }
  if vision.supported(os.environ["MODEL_NAME"]):
    name = vision.ROUTE
    while name in servers:  # never in place of one of the task's own
      name += "_"
    servers[name] = {"url": relay.viewer_url}
  return {
      **model,
      "toolsets": ["hermes-cli"],
      "agent": {
          "max_turns": MAX_TURNS,
          "disabled_toolsets": DISABLED_TOOLSETS,
          "reasoning_effort": reasoning_effort(),
      },
      "memory": {"memory_enabled": False, "user_profile_enabled": False},
      "compression": {"enabled": True, "threshold": 0.85},
      "terminal": {"backend": "task", "cwd": session.workdir, "timeout": 180},
      "delegation": {"max_iterations": DELEGATE_MAX_ITERATIONS},
      "checkpoints": {"enabled": False},
      "auxiliary": {
          "title_generation": {"enabled": False},
          "compression": summary_route(),
          "vision": {"timeout": AUX_TIMEOUT_SEC},
      },
      "curator": {"enabled": False},
      "security": {"allow_lazy_installs": False},
      "updates": {"check": False},
      "plugins": {"enabled": ["task_env"]},
      "mcp_servers": servers,
  }


def redact(text: str) -> str:
  """Returns `text` without the value of any `*_KEY` or `*_TOKEN` variable.

  Call it before shortening a text: the workflow's secret scan looks for whole
  keys and would miss one that was cut in half.

  Args:
    text: Text on its way to a log.
  """
  for name, value in os.environ.items():
    value = value.strip()
    if name.endswith(("_KEY", "_TOKEN")) and len(value) >= 8:
      text = text.replace(value, "[redacted]")
  return text


async def report(session: taskbridge.Session, text: str) -> None:
  """Logs `text` to the evaluator and to stderr, which `serve.log` captures.

  Args:
    session: The active task session.
    text: The message, already passed through `redact`.
  """
  print(text, file=sys.stderr, flush=True)
  await session.log(text)


def model_summary(provider: str) -> str:
  """Describes the model settings of a Hermes run, without any secret.

  Args:
    provider: The Hermes provider from `model_provider`.

  Returns:
    One line with the model, provider, reasoning level, endpoint host, and
    whether `MODEL_API_KEY` is set (its length, never its value).
  """
  url = os.environ.get("ANTHROPIC_BASE_URL") or os.environ.get("MODEL_BASE_URL")
  try:
    host = urllib.parse.urlsplit(url or "").hostname
  except ValueError:
    host = None
  size = len(os.environ.get("MODEL_API_KEY", ""))
  return (
      f"hermes start: model={os.environ['MODEL_NAME']} provider={provider}"
      f" reasoning_effort={reasoning_effort()} host={host or 'unknown'}"
      f" MODEL_API_KEY={f'set, {size} characters' if size else 'missing'}"
  )


def is_error(event: dict[str, Any]) -> bool:
  """Returns whether a stream-json event reports a failure of the run.

  Tool events do not count: a failed command is normal work for the agent.

  Args:
    event: The parsed event.
  """
  kind = event.get("type")
  if kind in ("text", "tool_use", "tool_result"):
    return False
  names = f"{kind} {event.get('subtype')}".lower()
  return (
      "error" in names
      or "fail" in names
      or bool(event.get("is_error") or event.get("error"))
  )


class Events:
  """Collects Hermes stream-json events and tracks the latest response text.

  The text emitted after the last tool call is stored as the session's final
  message so far, ensuring a cancelled task or an early exit still has an
  answer. The `result` event holds the final answer and token counts. Error
  events, and stdout lines that are not events, are logged and the last ones
  kept, so that a failed run can say what went wrong.
  """

  def __init__(self, session: taskbridge.Session):
    self.session, self.result, self.tail = session, {}, []
    self.text = ""  # this process's latest text, as in final_message
    self.errors = collections.deque(maxlen=KEPT_LINES)
    self.plain = collections.deque(maxlen=KEPT_LINES)  # stdout, not events
    self.kinds = collections.Counter()  # events seen, by type
    self.logged = collections.Counter()  # lines noted, by label

  async def note(self, label: str, kept: collections.deque, text: str) -> None:
    """Remembers a diagnostic line and logs it, up to `MAX_LOGGED` per label.

    Args:
      label: What the line is, for the log.
      kept: Where to remember it: `errors` or `plain`.
      text: The line.
    """
    text = redact(text)[:LOG_CHARS]
    kept.append(text)
    self.logged[label] += 1
    if self.logged[label] <= MAX_LOGGED:
      await report(self.session, f"hermes {label}: {text}")
    elif self.logged[label] == MAX_LOGGED + 1:
      await report(self.session, f"hermes {label}: further lines not logged")

  async def on_line(self, line: bytes) -> None:
    """Processes one line of stream-json output from Hermes.

    Args:
      line: Raw line bytes read from the Hermes stdout stream.
    """
    try:
      event = json.loads(line)
    except ValueError:
      event = None
    if not isinstance(event, dict):
      if text := line.decode("utf-8", "replace").strip():
        await self.note("stdout", self.plain, text)
      return
    kind = event.get("type")
    self.kinds[str(kind)[:40]] += 1
    if is_error(event):
      # the telling fields first, so that shortening the line keeps them
      order = ("type", "subtype", "error", "message")
      first = {k: event[k] for k in order if k in event}
      text = json.dumps({**first, **event}, ensure_ascii=False)
      await self.note("error event", self.errors, text)
    if kind == "result":
      self.result = event
    elif kind in ("tool_use", "tool_result"):
      self.tail = []
    elif kind == "text" and isinstance(event.get("text"), str):
      self.tail.append(event["text"])
      self.text = "".join(self.tail).strip() or self.text
      self.session.final_message = self.text or self.session.final_message

  @property
  def answer(self) -> str:
    """Returns the result event's final answer, or the latest text."""
    text = self.result.get("text")
    return (text.strip() if isinstance(text, str) else "") or self.text

  @property
  def failure(self) -> str:
    """Returns the best explanation of a failed run that stdout gave."""
    if self.errors:
      return self.errors[-1][:WHY_CHARS]
    if self.plain:  # the end, where a traceback names its exception
      return "\n".join(self.plain)[-WHY_CHARS:]
    seen = ", ".join(f"{k} x{n}" for k, n in self.kinds.items()) or "none"
    result = redact(json.dumps(self.result, ensure_ascii=False))[:WHY_CHARS]
    return f"no error reported (events: {seen[:WHY_CHARS]}; result: {result})"


class HermesFailed(RuntimeError):  # pylint: disable=g-bad-exception-name
  """Raised when Hermes kept exiting without finishing the task."""


async def run_hermes(
    session: taskbridge.Session, relay: vision.ViewerRelay, prompt: str
) -> tuple[taskbridge.Finished, Events]:
  """Runs one Hermes process in a home of its own and reports its token usage.

  Args:
    session: The active task session.
    relay: The local HTTP relay for the task container.
    prompt: The query for Hermes.

  Returns:
    A tuple of how the process ended and the events it printed.
  """
  with tempfile.TemporaryDirectory(
      prefix="hermes-", ignore_cleanup_errors=True
  ) as scratch:
    home = pathlib.Path(scratch)
    shutil.copytree(HERE / "task_env", home / "plugins" / "task_env")
    # hermes saves long command output to a local file and points the model at
    # it, but the model's file tools read the task container. A file at that
    # directory's path turns this off.
    (home / "cache").mkdir()
    (home / "cache" / "terminal-output").touch()
    query = home / "task.md"
    query.write_text(prompt, encoding="utf-8")
    provider, model, model_env = model_provider()
    # written as JSON, which is valid YAML, so serve.py does not need PyYAML
    (home / "config.yaml").write_text(
        json.dumps(hermes_config(session, relay, model), indent=2)
    )
    # hermes would pick up OPENAI_* on its own; it gets the key only under the
    # names its config reads (ANTHROPIC_API_KEY, OPENAI_KEY_ENV in model_env)
    env = {
        k: v
        for k, v in relay.env().items()
        if not k.startswith(("OPENAI_", "MODEL_"))
    }
    env.update(
        model_env,
        **TIMEOUT_ENV,
        HERMES_HOME=str(home),
        TERMINAL_ENV="task",
        TERMINAL_CWD=session.workdir,
        TASK_WORKDIR=session.workdir,
        TASKBRIDGE_DIR=str(HERE),
        NO_COLOR="1",
        TERM="dumb",
    )
    argv = [
        HERMES,
        "--yolo",
        "chat",
        "--query-file",
        str(query),
        "--format",
        "stream-json",
        "--model",
        os.environ["MODEL_NAME"],
        "--provider",
        provider,
        "--ignore-rules",
        "--source",
        "tool",
    ]
    left = session.time_left()
    if left is not None:
      argv += ["--run-budget", str(run_budget(left))]
    events = Events(session)
    await report(session, model_summary(provider))
    done = await taskbridge.run_process(
        argv,
        session,
        env=env,
        cwd=str(home),
        on_line=events.on_line,
        stop_before_sec=STOP_BEFORE_SEC,
        log_prefix="hermes: ",
    )
  tokens = events.result.get("tokens")
  if isinstance(tokens, dict) and tokens:
    n = {k: v for k, v in tokens.items() if isinstance(v, int)}
    # input_tokens counts cached prompt tokens too
    read = n.get("cache_read", 0)
    await session.usage(
        os.environ["MODEL_NAME"],
        cache_read_tokens=read,
        output_tokens=n.get("output", 0),
        input_tokens=n.get("input", 0) + read + n.get("cache_write", 0),
    )
  return done, events


async def solve(session: taskbridge.Session) -> str:
  """Runs Hermes on the task, resuming after an early exit.

  Args:
    session: The active task session.

  Returns:
    The final message produced by Hermes.

  Raises:
    HermesFailed: If no Hermes process finished the task. taskbridge then sends
      the last summary Hermes wrote, or ends the task with this error if there
      is none; the deliverables in the container are graded either way.
  """
  limit_time(session)
  why, quota = "", False
  async with vision.ViewerRelay(session) as relay:
    for run in range(MAX_RUNS):
      prompt = await task_prompt(session, resumed=run > 0, quota=quota)
      done, events = await run_hermes(session, relay, prompt)
      if done.stopped or session.cancelled.is_set():
        return (
            events.answer
            or session.final_message
            or "Stopped at the time limit before a final summary was written."
        )
      if done.code == 0 and events.answer:
        return events.answer
      why = (
          f"hermes run {run + 1} exited with code {done.code}"
          f"{'' if events.answer else ' and no answer'}:"
          f" {events.failure}; stderr:"
          f" {redact(done.stderr).strip()[-WHY_CHARS:] or 'nothing'}"
      )
      await report(session, why)
      quota = hit_quota(done, events)
      if run + 1 == MAX_RUNS:
        break
      wait, left = RESUME_WAIT_SEC[run], session.time_left()
      if left is not None and left < wait + MIN_RESUME_SEC:
        break
      with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(session.cancelled.wait(), wait)
  raise HermesFailed(why)


if __name__ == "__main__":
  taskbridge.run(solve)
