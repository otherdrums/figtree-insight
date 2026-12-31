from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import requests


@dataclass
class Task:
    id: str
    prompt: str
    gold_solution: str
    tests: list[dict[str, str]]  # [{"stdin":..., "stdout":...}]
    compile_cmd: list[str] = field(
        default_factory=lambda: [
            "gcc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-pipe",
            "-o",
            "main",
            "main.c",
        ]
    )
    tags: list[str] = field(default_factory=list)
    source: str = ""
    license: str = ""
    split: str = "heldout"
    context: str = ""  # optional house-style/context block (context-distillation suites)


@dataclass
class TurnResult:
    turn_idx: int
    loop_idx: int
    response_text: str
    token_in: int
    token_out: int
    wall_ms: int
    compile_ok: bool | None = None
    tests_passed: int | None = None
    tests_total: int | None = None
    pivotal: bool = False
    success_after_turn: bool = False
    insight_ids: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class TaskResult:
    task_id: str
    mode: str
    model_id: str
    success: bool
    turns_to_solution: int | None
    loops_to_solution: int | None
    model_calls: int
    tokens_in_total: int
    tokens_out_total: int
    wall_ms_total: int
    wall_ms_model: int
    wall_ms_compile_test: int
    compile_ok: bool | None
    tests_passed: int
    tests_total: int
    failure_mode: str | None
    insight_ids: list[str] = field(default_factory=list)
    turns: list[TurnResult] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        tasks.append(Task(**obj))
    return tasks


def _chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: int = 300,
    retries: int = 2,
    retry_delay: float = 10.0,
    seed: int = 42,
    insight_ids: list[str] | None = None,
    insight_mode: str = "off",
    steer: bool = False,
) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
        "seed": seed,
    }
    if insight_ids:
        payload["insight_ids"] = insight_ids
        payload["insight_mode"] = insight_mode
    if steer:  # figtree v3: opt this request's sequences into the applied cvec
        payload["steer"] = True
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as e:
            # 5xx = transient server-side condition (overload, slots busy) -> retry;
            # 4xx = our request is wrong -> never retry
            if e.response is not None and e.response.status_code >= 500:
                last = e
            else:
                raise
        except (requests.ReadTimeout, requests.ConnectionError) as e:
            last = e
        if attempt < retries:
            time.sleep(retry_delay * (attempt + 1))
    assert last is not None
    raise last


def _extract_code(text: str) -> str:
    # prefer ```c block
    import re

    m = re.search(r"```(?:c|C)?\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    # fallback: whole text if it looks like C
    if "#include" in text or "int main" in text:
        return text.strip() + "\n"
    return text.strip() + "\n"


def _compile_and_test(
    code: str, task: Task, timeout_s: int = 10
) -> tuple[bool, int, int, str | None, int]:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="figtree-insight-") as td:
        src = Path(td) / "main.c"
        src.write_text(code)
        # map "main.c" -> temp src path and "main" -> temp binary path
        cmd = []
        out = str(Path(td) / "main")
        for c in task.compile_cmd:
            if c == "main.c":
                cmd.append(str(src))
            elif c == "main":
                cmd.append(out)
            else:
                cmd.append(c)
        proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=timeout_s)
        compile_ms = int((time.time() - t0) * 1000)
        if proc.returncode != 0:
            err = (proc.stdout + "\n" + proc.stderr)[-2000:]
            return False, 0, len(task.tests), f"compile_error: {err}", compile_ms
        passed = 0
        for i, t in enumerate(task.tests):
            try:
                run = subprocess.run(
                    [out],
                    input=t.get("stdin", ""),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return (
                    False,
                    passed,
                    len(task.tests),
                    "runtime_fail: timeout",
                    int((time.time() - t0) * 1000),
                )
            got = (run.stdout or "").replace("\r\n", "\n")
            want = (t.get("stdout", "")).replace("\r\n", "\n")
            if got == want:
                passed += 1
            else:
                return (
                    False,
                    passed,
                    len(task.tests),
                    f"wrong_output: test {i} expected {want!r} got {got!r}",
                    int((time.time() - t0) * 1000),
                )
        return True, passed, len(task.tests), None, int((time.time() - t0) * 1000)


def run_task(
    task: Task,
    *,
    endpoint: str,
    model: str,
    mode: str = "baseline",
    max_turns: int = 4,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    insight_ids: list[str] | None = None,
    system_hint: str | None = None,
    system_extra: str = "",
    timeout: int = 600,
    retries: int = 2,
    retry_delay: float = 10.0,
    seed: int = 42,
    steer: bool | None = None,
) -> TaskResult:
    system = "You write correct, minimal C programs. Return only the full C source code in a single ```c block. No explanation."
    if system_hint:
        system += "\n\nKnown pitfalls / insights for this task class:\n" + system_hint
    if system_extra:  # figtree: verbatim system addition (context-distillation arms)
        system += "\n\n" + system_extra
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task.prompt},
    ]
    turns: list[TurnResult] = []
    total_in = total_out = model_ms = ct_ms = 0
    last_failure = None
    t0 = time.time()
    insight_ids = insight_ids or []
    steer = (mode == "treatment") if steer is None else steer

    for turn_idx in range(max_turns):
        m0 = time.time()
        try:
            resp = _chat_completion(
                endpoint,
                model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                retries=retries,
                retry_delay=retry_delay,
                seed=seed,
                insight_ids=insight_ids,
                insight_mode=("suffix_replay" if insight_ids else "off"),
                steer=steer,
            )
        except Exception as e:
            wall = int((time.time() - m0) * 1000)
            turns.append(
                TurnResult(
                    turn_idx=turn_idx,
                    loop_idx=turn_idx,
                    response_text="",
                    token_in=0,
                    token_out=0,
                    wall_ms=wall,
                    error=str(e),
                    insight_ids=insight_ids,
                )
            )
            total_ms = int((time.time() - t0) * 1000)
            return TaskResult(
                task.id,
                mode,
                model,
                False,
                None,
                turn_idx + 1,
                turn_idx + 1,
                total_in,
                total_out,
                total_ms,
                model_ms,
                ct_ms,
                None,
                0,
                len(task.tests),
                "server_error",
                insight_ids,
                turns,
                {"error": str(e)},
            )
        wall = int((time.time() - m0) * 1000)
        model_ms += wall
        choice = resp.get("choices", [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = resp.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or 0)
        tout = int(usage.get("completion_tokens") or 0)
        total_in += tin
        total_out += tout
        if not text.strip():
            tr = TurnResult(
                turn_idx=turn_idx,
                loop_idx=turn_idx,
                response_text=text,
                token_in=tin,
                token_out=tout,
                wall_ms=wall,
                compile_ok=None,
                tests_passed=0,
                tests_total=len(task.tests),
                pivotal=False,
                success_after_turn=False,
                insight_ids=insight_ids,
                error="empty_response",
            )
            turns.append(tr)
            last_failure = "empty_response: model returned no code"
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {
                    "role": "user",
                    "content": "You returned an empty response. Return only the full C source code in a single ```c block.",
                }
            )
            continue
        code = _extract_code(text)
        compile_ok, passed, total, failure, cwall = _compile_and_test(code, task)
        ct_ms += cwall
        success = compile_ok and passed == total
        tr = TurnResult(
            turn_idx=turn_idx,
            loop_idx=turn_idx,
            response_text=text,
            token_in=tin,
            token_out=tout,
            wall_ms=wall,
            compile_ok=compile_ok,
            tests_passed=passed,
            tests_total=total,
            pivotal=success and turn_idx > 0,
            success_after_turn=success,
            insight_ids=insight_ids,
            error=failure,
        )
        turns.append(tr)
        if success:
            total_ms = int((time.time() - t0) * 1000)
            return TaskResult(
                task.id,
                mode,
                model,
                True,
                turn_idx + 1,
                turn_idx + 1,
                turn_idx + 1,
                total_in,
                total_out,
                total_ms,
                model_ms,
                ct_ms,
                compile_ok,
                passed,
                total,
                None,
                insight_ids,
                turns,
            )
        # feedback for next turn
        last_failure = failure or "wrong_output"
        messages.append({"role": "assistant", "content": text})
        messages.append(
            {
                "role": "user",
                "content": f"That attempt failed.\n{last_failure}\n\nFix the code. Return only the full corrected C source in a single ```c block.",
            }
        )

    total_ms = int((time.time() - t0) * 1000)
    last = turns[-1] if turns else None
    failure_mode = (last_failure or "timeout").split(":")[0] if last_failure else "timeout"
    return TaskResult(
        task.id,
        mode,
        model,
        False,
        None,
        max_turns,
        max_turns,
        total_in,
        total_out,
        total_ms,
        model_ms,
        ct_ms,
        last.compile_ok if last else None,
        last.tests_passed if last and last.tests_passed is not None else 0,
        last.tests_total if last and last.tests_total is not None else len(task.tests),
        failure_mode,
        insight_ids,
        turns,
    )


def run_suite(tasks: list[Task], *, gap: float = 0.0, **kwargs: Any) -> list[TaskResult]:
    results = []
    for task in tasks:
        print(f"[bench] {task.id} ...", flush=True)
        r = run_task(task, **kwargs)
        print(
            f"[bench] {task.id} success={r.success} turns={r.turns_to_solution} tokens={r.tokens_in_total + r.tokens_out_total} failure={r.failure_mode}",
            flush=True,
        )
        results.append(r)
        if gap:
            time.sleep(gap)
    return results
