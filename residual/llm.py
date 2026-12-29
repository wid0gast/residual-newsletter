"""Model access: OpenRouter models that cost nothing today, or the reader's own Claude Code."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
API = "https://openrouter.ai/api/v1"


FORMATS = (("schema", "structured_outputs"), ("object", "response_format"))


class LLMError(Exception):
    pass


class OutOfBudget(LLMError):
    pass


def parse_json(text: str) -> dict:
    """Free models sometimes wrap JSON in prose or code fences."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("no JSON object in the reply")
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"invalid JSON: {e.msg}") from e
    if not isinstance(out, dict):
        raise LLMError("reply is not an object")
    return out


def choose_models(catalogue: list[dict], cfg: dict) -> list[tuple[str, str]]:
    """Rank today's free text models by our preferences. The free list changes monthly, so no slug is hard-coded.

    Each comes with the strongest output format it supports. "none" is acceptable: the prompt asks for JSON, and
    every answer is parsed and checked anyway.
    """
    avoid = re.compile(cfg["avoid"], re.I)
    ok = []
    for m in catalogue:
        price = m.get("pricing", {})
        arch = m.get("architecture", {})
        params = m.get("supported_parameters", [])
        if (m["id"].endswith(":free") and not m["id"].startswith("~")
                and all(float(v or 0) == 0 for v in price.values() if isinstance(v, (str, int, float)))
                and "text" in arch.get("output_modalities", ["text"])
                and (m.get("context_length") or 0) >= cfg["min_context"]
                and not avoid.search(m["id"])):
            pref = next((i for i, p in enumerate(cfg["prefer"]) if re.search(p, m["id"])), len(cfg["prefer"]))
            fmt = next((f for f, p in FORMATS if p in params), "none")
            ok.append((pref, fmt == "none", -(m.get("created") or 0), m["id"], fmt))
    return [(x[3], x[4]) for x in sorted(ok, key=lambda x: x[:4])]


class Trace:
    """Keeps every model call on disk, when RESIDUAL_TRACE names a folder.

    The free quota is 50 requests a day. With a record, an answer can be studied, re-checked after a change to the
    checker, and reused for an identical question, all without spending another request.
    """

    def __init__(self, folder: str | None):
        self.path = Path(folder) / "calls.jsonl" if folder else None
        self.rows: list[dict] = []
        if self.path and self.path.exists():
            self.rows = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        return hashlib.sha256(f"{model}\0{system}\0{user}".encode()).hexdigest()[:20]

    def used_today(self) -> int:
        today = datetime.now(timezone.utc).date().isoformat()
        return sum(r["at"][:10] == today for r in self.rows)

    def answer(self, key: str) -> dict | None:
        return next((r for r in reversed(self.rows) if r["key"] == key and r["ok"]), None)

    def add(self, **row) -> None:
        row["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.rows.append(row)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


class OpenRouter:
    def __init__(self, cfg: dict, key: str | None = None, transport: httpx.BaseTransport | None = None):
        self.cfg, self.calls, self.last = cfg, 0, 0.0
        self.trace = Trace(os.environ.get("RESIDUAL_TRACE"))
        key = key or os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        self.client = httpx.Client(timeout=180, transport=transport, headers={
            "Authorization": f"Bearer {key}", "X-Title": "Residual newsletter"})
        self.must_think: set[str] = set()
        self.failures: dict[str, int] = {}
        self.hold_back = 0                      # requests kept for something still to come
        self.gap = 0 if transport else cfg["min_seconds_between_calls"]
        try:
            r = self.client.get(f"{API}/models").raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"cannot list models: {type(e).__name__}") from e
        catalogue = r.json()["data"]
        self.remaining = self._remaining()
        self.models = choose_models(catalogue, cfg)
        self.thinks = {m["id"] for m in catalogue if "reasoning" in m.get("supported_parameters", [])}
        if not self.models:
            raise LLMError("no suitable free model is available today")
        log.info("free models today: %s", [m for m, _ in self.models][:5])

    def _remaining(self) -> int | None:
        """What OpenRouter says is left today. It also counts failed requests and other uses of the same account."""
        try:
            daily = self.client.get(f"{API}/key").raise_for_status().json()["data"]["free_model_daily_requests"]
            log.info("free requests left today: %s of %s", daily["remaining"], daily["limit"])
            return int(daily["remaining"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return None                         # then our own count, below, is the limit

    def _spent(self) -> bool:
        if self.calls >= self.cfg["max_calls"] - self.hold_back:
            return True
        if self.remaining is not None:
            return self.calls >= self.remaining - self.cfg["keep_in_reserve"] - self.hold_back
        return self.trace.used_today() >= self.cfg["max_calls_per_day"] - self.hold_back

    def complete(self, system: str, user: str, schema: dict, tag: str = "") -> tuple[dict, str]:
        try:
            return self._ask(system, user, schema, tag)
        except OutOfBudget:                     # an answer some other model already gave costs nothing
            for model, _ in self.models:
                if saved := self.trace.answer(Trace.key(model, system, user)):
                    return parse_json(saved["content"]), saved["served_by"]
            raise

    def _ask(self, system: str, user: str, schema: dict, tag: str) -> tuple[dict, str]:
        error = "no attempt made"
        # A model that keeps failing goes to the back, or every story would spend a request finding out again.
        order = sorted(self.models, key=lambda m: self.failures.get(m[0], 0))
        for model, form in order[:4]:
            key = Trace.key(model, system, user)
            if saved := self.trace.answer(key):
                return parse_json(saved["content"]), saved["served_by"]
            if self._spent():
                raise OutOfBudget("call budget reached")
            time.sleep(max(0.0, self.last + self.gap - time.monotonic()))
            self.calls += 1
            body = {"model": model, "temperature": 0.2, "max_tokens": 8000,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if form == "schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": "story", "strict": True, "schema": schema}}
            elif form == "object":
                body["response_format"] = {"type": "json_object"}
            if model in self.thinks:            # thinking used up a whole 8,000-token answer, even at low effort
                body["reasoning"] = {"effort": "low"} if model in self.must_think else {"enabled": False}
            row: dict = {"key": key, "tag": tag, "model": model, "ok": False, "system": system, "user": user}
            started = time.monotonic()
            try:
                r = self.client.post(f"{API}/chat/completions", json=body)
                if r.status_code == 400 and "easoning is mandatory" in r.text:
                    self.must_think.add(model)
                    body["reasoning"] = {"effort": "low"}
                    if self._spent():
                        raise OutOfBudget("call budget reached")
                    time.sleep(self.gap)
                    self.calls += 1
                    r = self.client.post(f"{API}/chat/completions", json=body)
                self.last = time.monotonic()
                data = r.json()
                if r.status_code == 401:
                    self.remaining = 0      # nothing more is sent, but saved answers still work
                    raise OutOfBudget("OpenRouter rejected the key")
                if r.status_code == 429 and "per-day" in r.text:
                    self.remaining = 0
                    raise OutOfBudget("OpenRouter says the daily quota is used up")
                if r.status_code != 200 or "error" in data:
                    raise LLMError(f"HTTP {r.status_code} {str(data.get('error', ''))[:160]}")
                choice, served = data["choices"][0], data.get("model", model)
                row.update(content=choice["message"]["content"], finish=choice.get("finish_reason"),
                           usage=data.get("usage"), served_by=served)
                out = parse_json(str(row["content"] or ""))
                row["ok"] = True
                self.failures[model] = 0
                return out, served
            except (LLMError, httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
                if isinstance(e, OutOfBudget):
                    raise
                self.failures[model] = self.failures.get(model, 0) + 1
                error = f"{model}: {type(e).__name__} {e}"
                row["error"] = error[:400]
                log.warning("%s failed (%s)", tag, error[:220])
            finally:
                self.trace.add(**row, seconds=round(time.monotonic() - started, 1))
        raise LLMError(error)


class ClaudeCode:
    """Writes with the Claude Code on this computer, so it uses that person's own Claude plan and needs no key."""

    disclosure = "Claude wrote the entries, through Claude Code."

    def __init__(self, cfg: dict):
        self.cfg, self.calls, self.hold_back, self.stopped = cfg, 0, 0, ""
        self.trace = Trace(os.environ.get("RESIDUAL_TRACE"))
        if not shutil.which("claude"):
            raise LLMError("Claude Code is not installed, or not on the PATH")

    def complete(self, system: str, user: str, schema: dict, tag: str = "") -> tuple[dict, str]:
        key = Trace.key(f"claude-code/{self.cfg['model']}", system, user)
        if saved := self.trace.answer(key):
            return parse_json(saved["content"]), saved["served_by"]
        if self.stopped or self.calls >= self.cfg["max_calls"] - self.hold_back:
            raise OutOfBudget(self.stopped or "call budget reached")
        self.calls += 1
        # Source pages are untrusted, so this Claude has no tools, and none of the person's settings, plugins or servers.
        command = ["claude", "-p", "--output-format", "json", "--model", self.cfg["model"], "--tools", "", "--strict-mcp-config",
                   "--setting-sources", "", "--no-session-persistence", "--system-prompt", system, "--json-schema", json.dumps(schema)]
        # With an API key in the environment, Claude Code could bill that account and not use the plan.
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENROUTER_API_KEY")}
        row: dict = {"key": key, "tag": tag, "model": f"claude-code/{self.cfg['model']}", "ok": False, "system": system, "user": user}
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as empty:
                r = subprocess.run(command, input=user, capture_output=True, encoding="utf-8", timeout=self.cfg["timeout"], cwd=empty, env=env)
            try:
                data = json.loads(r.stdout)
            except ValueError as e:
                raise LLMError(f"Claude Code: {(r.stderr or r.stdout).strip()[:200] or 'no answer'}") from e
            if data.get("is_error") or r.returncode:
                said = str(data.get("result", ""))[:200]
                if re.search(r"(?i)\blimit\b|/login|log in|credit", said):          # every other story would hear the same
                    self.stopped = f"Claude Code: {said}"
                    raise OutOfBudget(self.stopped)
                raise LLMError(f"Claude Code: {said}")
            out = data.get("structured_output") or parse_json(str(data.get("result", "")))
            if not isinstance(out, dict):
                raise LLMError("reply is not an object")
            used = data.get("modelUsage") or {}
            served = max(used, key=lambda m: used[m].get("outputTokens", 0)) if used else self.cfg["model"]
            row.update(content=json.dumps(out, ensure_ascii=False), served_by=served, ok=True)
            return out, served
        except (OSError, subprocess.SubprocessError) as e:
            row["error"] = type(e).__name__
            raise LLMError(f"Claude Code: {type(e).__name__}") from e
        except LLMError as e:
            row["error"] = str(e)[:400]
            log.warning("%s failed (%s)", tag, str(e)[:220])
            raise
        finally:
            self.trace.add(**row, seconds=round(time.monotonic() - started, 1))


class Replay:
    """Answers from a file. Used by the tests, and to rebuild a past issue exactly."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.answers, self.model, self.calls = data["answers"], data["model"], 0
        self.disclosure = data.get("disclosure", "")

    def complete(self, system: str, user: str, schema: dict, tag: str = "") -> tuple[dict, str]:
        self.calls += 1
        if tag not in self.answers:
            raise LLMError(f"no saved answer for {tag}")
        return self.answers[tag], self.model
