# SPDX-License-Identifier: Apache-2.0

"""The `view_image` tool: lets the agent look at images and PDF pages.

`ViewerRelay` is the task relay plus one local MCP server, `{url}/viewer`, whose
single tool reads an image (or renders a PDF page) in the task container, sends
it with a question to the task's own declared model, and returns the answer as
text. The agent therefore keeps a text-only history: an image is paid for once,
not again on every later turn.

Every call is reported through `session.usage`, so it counts in the run's cost.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import shlex
from typing import Any
import uuid

import httpx
import taskbridge

ROUTE = "viewer"
# Models that take no image input: they are not offered the tool
TEXT_ONLY = ("gpt-oss", "glm")
# Models without reasoning levels, which are sent none
NO_EFFORT = ("gemma", "llama")
# Reading a picture needs little reasoning, and every image model with levels
# accepts this one
EFFORT = "low"
MAX_TOKENS = 16_000
MAX_IMAGE_BYTES = 7_000_000
# The whole call, retries included. MCP clients commonly give a tool 120 s.
CALL_TIMEOUT_SEC = 110
ATTEMPTS = 3
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_DPI, MIN_DPI, MAX_DPI = 110, 36, 300

SYSTEM = (
    "You read engineering drawings, scans, charts, photos and rendered pages"
    " for an engineer who cannot see them. Answer the question from what is"
    " visible only. Transcribe numbers, units, labels, tags and notes exactly."
    " Say plainly when something is illegible, cut off or absent; never guess a"
    " value."
)

TOOL = {
    "name": "view_image",
    "description": (
        "Look at an image file (PNG, JPEG, WebP or GIF) or one page of a PDF in"
        " the task container and get a written answer to a question about it."
        " Use it for drawings, scans, charts and photos, and to check how a"
        " deliverable renders. Ask something specific. For small text, crop the"
        " region to a new image under /tmp first, or raise dpi for a PDF."
        " Prefer text extraction when the file has a text layer."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path of the image or PDF in the task container",
            },
            "question": {
                "type": "string",
                "description": "What to read or check in it",
            },
            "page": {
                "type": "integer",
                "description": "PDF only: page number, from 1 (default 1)",
            },
            "dpi": {
                "type": "integer",
                "description": (
                    f"PDF only: resolution, {MIN_DPI}-{MAX_DPI} (default"
                    f" {DEFAULT_DPI})"
                ),
            },
        },
        "required": ["path", "question"],
    },
}


class ViewError(Exception):
  """Raised with a message for the agent when an image cannot be viewed."""


def supported(model: str) -> bool:
  """Returns whether `model` takes image input."""
  return not any(name in model.lower() for name in TEXT_ONLY)


def image_type(data: bytes) -> str | None:
  """Returns the MIME type of image `data` by its first bytes, or None."""
  if data.startswith(b"\x89PNG\r\n\x1a\n"):
    return "image/png"
  if data.startswith(b"\xff\xd8\xff"):
    return "image/jpeg"
  if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
    return "image/webp"
  if data.startswith((b"GIF87a", b"GIF89a")):
    return "image/gif"
  return None


async def render_page(
    session: taskbridge.Session, path: str, page: int, dpi: int
) -> bytes:
  """Renders one PDF page to JPEG in the task container and returns its bytes.

  Uses `pdftoppm`, or PyMuPDF where that is not installed.

  Args:
    session: The active task session.
    path: Path of the PDF in the task container.
    page: Page number, from 1.
    dpi: Resolution to render at.

  Returns:
    The JPEG file's bytes.

  Raises:
    ViewError: If the page could not be rendered.
  """
  stem = f"/tmp/.view-{uuid.uuid4().hex}"
  source = shlex.quote(path)
  script = (
      "import sys, fitz; d = fitz.open(sys.argv[1]);"
      " d[int(sys.argv[2]) - 1].get_pixmap(dpi=int(sys.argv[3]))"
      ".save(sys.argv[4])"
  )
  try:
    result = await session.exec(
        "if command -v pdftoppm >/dev/null 2>&1; then"
        f" pdftoppm -jpeg -r {dpi} -f {page} -l {page} -singlefile --"
        f" {source} {stem};"
        f" else python3 -c {shlex.quote(script)} {source} {page} {dpi}"
        f" {stem}.jpg; fi",
        60,
    )
    if result.get("exit_code") != 0:
      why = (result.get("output") or "").strip()[-400:]
      raise ViewError(
          f"page {page} of {path} could not be rendered: {why or 'no output'}."
          " Convert it to PNG yourself and pass that file."
      )
    return await session.read_file(f"{stem}.jpg")
  finally:
    # tidying up must not hide why the page could not be read
    with contextlib.suppress(taskbridge.TaskError, taskbridge.Cancelled):
      await session.exec(f"rm -f {stem}.jpg", 30)


async def load_image(
    session: taskbridge.Session, args: dict[str, Any]
) -> tuple[str, bytes]:
  """Reads the image or PDF page that the tool arguments name.

  Args:
    session: The active task session.
    args: The tool call's arguments.

  Returns:
    A tuple of `(mime_type, image_bytes)`.

  Raises:
    ViewError: If the file is no readable image, or is too large to send.
  """
  path = args["path"]
  if path.lower().endswith(".pdf"):
    page = taskbridge.positive_int(args.get("page"), 1)
    dpi = taskbridge.positive_int(args.get("dpi"), DEFAULT_DPI, MAX_DPI)
    data = await render_page(session, path, page, max(dpi, MIN_DPI))
  else:
    data = await session.read_file(path)
  kind = image_type(data)
  if kind is None:
    raise ViewError(
        f"{path} is not a PNG, JPEG, WebP or GIF image: convert it to PNG and"
        " pass that file"
    )
  if len(data) > MAX_IMAGE_BYTES:
    raise ViewError(
        f"the image is {len(data)} bytes, over the {MAX_IMAGE_BYTES} this tool"
        " sends: crop or downscale it, or lower dpi"
    )
  return kind, data


def request_body(
    model: str, question: str, kind: str, data: bytes
) -> dict[str, Any]:
  """Builds the Chat Completions request that asks `model` about an image."""
  url = f"data:{kind};base64,{base64.b64encode(data).decode()}"
  body = {
      "model": model,
      "max_tokens": MAX_TOKENS,
      "messages": [
          {"role": "system", "content": SYSTEM},
          {
              "role": "user",
              "content": [
                  {"type": "text", "text": question},
                  {"type": "image_url", "image_url": {"url": url}},
              ],
          },
      ],
  }
  if not any(name in model.lower() for name in NO_EFFORT):
    body["reasoning_effort"] = EFFORT
  return body


async def ask_model(body: dict[str, Any]) -> dict[str, Any]:
  """Posts `body` to the task's model, retrying transient failures.

  Args:
    body: The Chat Completions request.

  Returns:
    The parsed Chat Completions response.

  Raises:
    ViewError: If the model refuses the request or keeps failing.
  """
  url = os.environ["MODEL_BASE_URL"].rstrip("/") + "/chat/completions"
  headers = {"Authorization": f"Bearer {os.environ.get('MODEL_API_KEY', '')}"}
  why = ""
  # httpx takes the egress proxy from the environment
  async with httpx.AsyncClient(timeout=CALL_TIMEOUT_SEC) as client:
    for attempt in range(ATTEMPTS):
      if attempt:
        await asyncio.sleep(4 * attempt)
      try:
        reply = await client.post(url, json=body, headers=headers)
      except httpx.TransportError as exc:
        why = type(exc).__name__
        continue
      if reply.status_code == 200:
        try:
          answer = reply.json()
        except ValueError:
          answer = None
        if isinstance(answer, dict):
          return answer
        why = "a reply that is not a JSON object"
        continue
      why = f"HTTP {reply.status_code}: {reply.text[:300]}"
      if reply.status_code not in RETRY_STATUS:
        break
  raise ViewError(f"the model did not answer about the image ({why})")


def answer_text(reply: dict[str, Any]) -> str:
  """Returns the text of a Chat Completions response, or "" if it has none."""
  choices = reply.get("choices")
  first = choices[0] if isinstance(choices, list) and choices else {}
  content = ((first or {}).get("message") or {}).get("content")
  if isinstance(content, list):
    content = "".join(
        str(p.get("text") or "") for p in content if isinstance(p, dict)
    )
  return content.strip() if isinstance(content, str) else ""


async def report_usage(
    session: taskbridge.Session, model: str, usage: Any
) -> None:
  """Reports a response's token counts, hidden reasoning tokens included."""
  if not isinstance(usage, dict):
    return
  count = taskbridge.positive_int
  prompt = count(usage.get("prompt_tokens"), 0)
  details = usage.get("prompt_tokens_details")
  await session.usage(
      model,
      input_tokens=prompt,
      # some endpoints leave reasoning out of completion_tokens but not out of
      # the total
      output_tokens=max(
          count(usage.get("completion_tokens"), 0),
          count(usage.get("total_tokens"), 0) - prompt,
      ),
      cache_read_tokens=count(
          details.get("cached_tokens") if isinstance(details, dict) else 0, 0
      ),
  )


async def view_image(session: taskbridge.Session, args: Any) -> str:
  """Runs one `view_image` call.

  Args:
    session: The active task session.
    args: The tool call's arguments.

  Returns:
    The model's answer about the image.

  Raises:
    ViewError: If the arguments are invalid or the image cannot be viewed.
  """
  if not isinstance(args, dict) or not all(
      isinstance(args.get(k), str) and args[k].strip()
      for k in ("path", "question")
  ):
    raise ViewError("path and question are both required, as text")
  model = os.environ["MODEL_NAME"]
  try:
    async with asyncio.timeout(CALL_TIMEOUT_SEC):
      kind, data = await load_image(session, args)
      reply = await ask_model(request_body(model, args["question"], kind, data))
  except TimeoutError:
    raise ViewError(
        f"no answer within {CALL_TIMEOUT_SEC} s: try a smaller crop or a"
        " narrower question"
    ) from None
  except taskbridge.TaskError as exc:
    raise ViewError(str(exc)) from None
  await report_usage(session, model, reply.get("usage"))
  text = answer_text(reply)
  if not text:
    raise ViewError("the model returned no text about the image: ask again")
  return text


class ViewerRelay(taskbridge.Relay):
  """The task relay, plus the `view_image` MCP server at `viewer_url`."""

  def __init__(self, session: taskbridge.Session):
    super().__init__(session)
    # images are held in memory as base64: a few at a time
    self._slots = asyncio.Semaphore(2)

  @property
  def viewer_url(self) -> str:
    """Returns the local URL of the `view_image` MCP server."""
    return f"{self.url}/{ROUTE}/"

  async def _route(self, method, path, query, headers, body):
    """Answers the viewer's requests and passes every other one on."""
    if path.rstrip("/") != f"/{self.token}/{ROUTE}":
      return await super()._route(method, path, query, headers, body)
    if method != "POST":  # no server-sent event stream and no session to end
      return 405, {"Allow": "POST"}, b""
    try:
      message = json.loads(body)
    except ValueError:
      message = None
    if not isinstance(message, dict):
      reply = _error(None, -32700, "the body is one JSON-RPC message")
    elif "id" not in message:  # a notification
      return 202, {}, b""
    else:
      reply = await self._answer(message)
    return (
        200,
        {"Content-Type": "application/json"},
        json.dumps(reply).encode(),
    )

  async def _answer(self, message: dict[str, Any]) -> dict[str, Any]:
    """Answers one JSON-RPC request of the MCP client."""
    rid, method = message["id"], message.get("method")
    params = message.get("params")
    params = params if isinstance(params, dict) else {}
    if method == "initialize":
      asked = params.get("protocolVersion")
      return _result(rid, {
          "protocolVersion": (
              asked
              if isinstance(asked, str)
              else taskbridge.MCPClient.VERSION
          ),
          "capabilities": {"tools": {}},
          "serverInfo": {"name": ROUTE, "version": "1.0"},
      })
    if method == "ping":
      return _result(rid, {})
    if method == "tools/list":
      return _result(rid, {"tools": [TOOL]})
    if method != "tools/call":
      return _error(rid, -32601, f"no method {method}")
    if params.get("name") != TOOL["name"]:
      return _error(rid, -32602, f"no tool {params.get('name')}")
    try:
      async with self._slots:
        text, failed = (
            await view_image(self.session, params.get("arguments")),
            False,
        )
    except ViewError as exc:
      text, failed = f"view_image: {exc}", True
    return _result(
        rid, {"content": [{"type": "text", "text": text}], "isError": failed}
    )


def _result(rid: Any, result: dict[str, Any]) -> dict[str, Any]:
  """Builds a JSON-RPC success response."""
  return {"jsonrpc": "2.0", "id": rid, "result": result}


def _error(rid: Any, code: int, message: str) -> dict[str, Any]:
  """Builds a JSON-RPC error response."""
  return {
      "jsonrpc": "2.0",
      "id": rid,
      "error": {"code": code, "message": message},
  }
