"""
autonomous_analyst.py - Planner / Coder / Critic agents, local fallback engine, Q&A.

Flow of `run_analysis()` (a generator that yields UI events):
    Planner -> Coder -> Critic (up to 2 rounds) -> sandboxed execution (+1 repair) -> Report writer
Any LLM failure (429 / 503 / network / bad JSON / no API key) drops to the Local Fallback
Engine, which builds a complete Markdown report using pandas only.

Token discipline: prompts only ever contain `compact_metadata()`, a `.head(10)` preview,
`describe()` stats and truncated error messages - never raw dataframes.

SECURITY NOTE: LLM-written code runs through an AST allow-list and restricted builtins.
That is defence in depth, NOT a hard sandbox. For untrusted multi-tenant deployments run
the executor in a separate container / process with no network.
"""
from __future__ import annotations

import ast
import builtins
import json
import logging
import os
import re
import threading

from difflib import get_close_matches
import time
import traceback
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from file_agent import compact_metadata

logger = logging.getLogger("kinetix.analyst")

DEFAULT_GOAL = "Give me a complete analysis of this dataset: data quality, key patterns, relationships and anomalies."
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


# =========================================================================== formatting
def fmt_num(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if np.isnan(f):
            return "NaN"
        if np.isinf(f):
            return "inf" if f > 0 else "-inf"
        if f.is_integer() and abs(f) < 1e15:
            return f"{int(f):,}"
        if f != 0 and abs(f) < 0.001:
            return f"{f:.4g}"
        return f"{f:,.4f}".rstrip("0").rstrip(".")
    return str(v)


def truncate(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 15] + "\n...[truncated]"


def md_table(data: Any, max_rows: int = 10, max_cols: int = 12, max_cell: int = 40, index: bool = False) -> str:
    """Dependency-free Markdown table (avoids needing `tabulate`)."""
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if not isinstance(data, pd.DataFrame):
        return str(data)
    total_rows = len(data)
    d = data.iloc[:max_rows, :max_cols]
    if index:
        d = d.reset_index()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in d.itertuples(index=False, name=None):
        cells = []
        for v in row:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            else:
                cells.append(fmt_num(v).replace("|", "\\|").replace("\n", " ")[:max_cell])
        lines.append("| " + " | ".join(cells) + " |")
    if total_rows > max_rows:
        lines.append(f"\n_Showing {max_rows} of {total_rows:,} rows._")
    return "\n".join(lines)


def format_value(value: Any, max_chars: int = 3000) -> str:
    """Render any computed result as compact text for prompts / UI."""
    if isinstance(value, pd.Series):
        value = value.replace([np.inf, -np.inf], np.nan).head(25).rename(value.name or "value").to_frame().reset_index()
    if isinstance(value, pd.DataFrame):
        value = value.replace([np.inf, -np.inf], np.nan)
        return truncate(md_table(value, max_rows=20), max_chars)
    if isinstance(value, dict):
        try:
            return truncate(json.dumps({str(k): _jsonable(v) for k, v in list(value.items())[:30]}, indent=2, default=str), max_chars)
        except Exception:
            return truncate(str(value), max_chars)
    if isinstance(value, (list, tuple, set)):
        return truncate(str([_jsonable(v) for v in list(value)[:30]]), max_chars)
    return truncate(fmt_num(value), max_chars)


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (np.isnan(v) or np.isinf(v)) else float(v)
    if isinstance(v, (pd.Series, pd.DataFrame)):
        return format_value(v, 500)
    return v if isinstance(v, (str, int, bool, type(None))) else str(v)


def short_error(exc: BaseException) -> str:
    """Concise traceback: exception line plus the line number inside generated code."""
    line = ""
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == "<kinetix>":
            line = f" (line {frame.lineno})"
    return truncate(f"{type(exc).__name__}: {exc}{line}", 400)


# =========================================================================== LLM client
class LLMUnavailable(Exception):
    """Provider is rate-limited, overloaded, misconfigured or unreachable."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


_breaker_until = 0.0
_breaker_lock = threading.Lock()


def _trip_breaker(seconds: float = 30.0) -> None:
    global _breaker_until
    with _breaker_lock:
        _breaker_until = time.time() + seconds


def resolve_gemini_model() -> str:
    raw = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    if raw.startswith("models/"):
        raw = raw[len("models/"):]
    if raw.endswith("-flas"):
        raw = f"{raw}h"
    return raw or DEFAULT_GEMINI_MODEL


def llm_configured() -> bool:
    return bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip())


def _extract_api_error(resp: requests.Response) -> str:
    try:
        err = resp.json().get("error", {})
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:180]
    except (ValueError, TypeError, AttributeError):
        pass
    return resp.text[:160]


def call_llm(prompt: str, system: str = "", json_mode: bool = False, max_tokens: int = 2048,
             retries: int = 1, timeout: float = 45.0, temperature: float = 0.2) -> str:
    """Gemini REST call. Raises LLMUnavailable on anything that should trigger the fallback."""
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise LLMUnavailable("GEMINI_API_KEY is not configured.")
    if time.time() < _breaker_until:
        raise LLMUnavailable("AI provider is cooling down after a recent rate limit or outage.", 503)

    model = resolve_gemini_model()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"

    last: LLMUnavailable = LLMUnavailable("Unknown LLM failure.")
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                                 json=body, timeout=timeout)
        except requests.RequestException as exc:
            last = LLMUnavailable(f"Network error talking to the AI provider: {type(exc).__name__}")
        else:
            if resp.status_code == 200:
                text = ""
                try:
                    payload = resp.json()
                    candidates = payload.get("candidates") or []
                    if candidates:
                        parts = (candidates[0].get("content") or {}).get("parts") or []
                        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                except (KeyError, IndexError, TypeError, ValueError):
                    text = ""
                if text.strip():
                    return text
                last = LLMUnavailable("The AI provider returned an empty or blocked response.", 200)
            elif resp.status_code in RETRYABLE_STATUS:
                last = LLMUnavailable(f"AI provider is rate-limited or busy (HTTP {resp.status_code}).", resp.status_code)
                if resp.status_code in (429, 503):
                    _trip_breaker()
            else:
                detail = _extract_api_error(resp)
                raise LLMUnavailable(f"AI provider error (HTTP {resp.status_code}): {detail}", resp.status_code)
        if attempt < retries:
            time.sleep(1.2 * (attempt + 1))
    raise last


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, flags=re.S | re.I)
    if fence:
        return fence.group(1).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _repair_json_text(candidate: str) -> str:
    # Remove trailing commas before closing } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    # Remove ASCII control chars other than standard whitespace
    repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", repaired)
    return repaired


def parse_json(text: str) -> Any:
    """Parse JSON robustly from LLM output, stripping fences, trailing prose, and minor syntax glitches."""
    if not text or not text.strip():
        raise ValueError("Model returned empty output instead of JSON.")

    cleaned = _strip_json_fences(text)
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
    if not starts:
        raise ValueError("No JSON object or array found in model output.")
    start = min(starts)
    snippet = cleaned[start:]

    decoder = json.JSONDecoder(strict=False)
    try:
        obj, _ = decoder.raw_decode(snippet)
        return obj
    except json.JSONDecodeError:
        pass

    repaired = _repair_json_text(snippet)
    try:
        obj, _ = decoder.raw_decode(repaired)
        return obj
    except json.JSONDecodeError:
        pass

    end_brace = max(repaired.rfind("}"), repaired.rfind("]"))
    if end_brace > 0:
        bounded = _repair_json_text(repaired[: end_brace + 1])
        try:
            return json.loads(bounded, strict=False)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in model output: {exc.msg}") from exc
    raise ValueError("Malformed or incomplete JSON in model output.")


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


# =========================================================================== sandbox
_FORBIDDEN_NAMES = {
    "exec", "eval", "compile", "open", "input", "breakpoint", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "dir", "help", "exit", "quit", "memoryview", "__import__", "os", "sys", "subprocess",
}
_FORBIDDEN_ATTRS = {
    "read_csv", "read_excel", "read_json", "read_pickle", "read_parquet", "read_sql", "read_html", "read_table",
    "read_feather", "read_hdf", "to_csv", "to_excel", "to_json", "to_pickle", "to_parquet", "to_sql", "to_html",
    "to_hdf", "to_feather", "to_clipboard", "to_latex", "eval", "query", "load", "save", "savetxt", "fromfile",
    "tofile", "system", "popen",
}
_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "map", "max",
    "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "filter", "slice",
    "True", "False", "None", "ValueError", "KeyError", "TypeError", "ZeroDivisionError", "Exception",
)
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES}


def validate_code(code: str) -> List[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]
    problems = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.add("imports are not allowed (pd, np and df are already available)")
        elif isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.add(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and (node.attr in _FORBIDDEN_ATTRS or node.attr.startswith("_")):
            problems.add(f"use of attribute '.{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Await)):
            problems.add(f"{type(node).__name__} statements are not allowed")
    return sorted(problems)


def _sandbox_exec(code: str, df: pd.DataFrame, inject: Dict[str, Any], outputs: List[str],
                  timeout: float = 20.0) -> Dict[str, Any]:
    problems = validate_code(code)
    if problems:
        return {"ok": False, "error": "; ".join(problems), "values": {}}

    env: Dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "pd": pd, "np": np, "df": df.copy(deep=True)}
    env.update(inject)
    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            with np.errstate(all="ignore"):
                exec(compile(code, "<kinetix>", "exec"), env, env)
            box["ok"] = True
        except BaseException as exc:  # noqa: BLE001 - generated code can raise anything
            box["error"] = short_error(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return {"ok": False, "error": f"Execution timed out after {timeout:.0f}s.", "values": {}}
    if "error" in box:
        return {"ok": False, "error": box["error"], "values": {}}
    return {"ok": True, "error": None, "values": {k: env.get(k) for k in outputs}}


def execute_analysis(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    out = _sandbox_exec(code, df, {"results": {}}, ["results"])
    if not out["ok"]:
        return {"ok": False, "error": out["error"], "results": {}}
    raw = out["values"]["results"]
    if not isinstance(raw, dict) or not raw:
        return {"ok": False, "error": "The code did not populate the `results` dict.", "results": {}}
    results = {str(k)[:80]: format_value(v) for k, v in list(raw.items())[:12]}
    return {"ok": True, "error": None, "results": results}


# =========================================================================== critic (static)
def static_critic(code: str) -> List[Dict[str, str]]:
    """Programmatic review: cheap, deterministic, runs even when the LLM is down."""
    issues: List[Dict[str, str]] = []

    def add(sev: str, msg: str) -> None:
        issues.append({"severity": sev, "message": msg})

    for problem in validate_code(code):
        add("blocker", problem)
    if any(i["message"].startswith("SyntaxError") for i in issues):
        return issues

    tree = ast.parse(code)
    if not re.search(r"\bresults\s*\[", code):
        add("blocker", "Nothing is written to `results[...]`, so no output would be captured.")

    if re.search(r"\b(plt|sns|matplotlib)\b|\.plot\(", code):
        add("blocker", "Plotting is not allowed here; charts are produced by the chart service.")

    unguarded_div = False
    guarded_index = False
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            right = node.right
            if not (
                isinstance(right, ast.Constant)
                and isinstance(right.value, (int, float))
                and right.value != 0
            ):
                unguarded_div = True
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == 0:
            guarded_index = True

    if unguarded_div:
        add("warning", "Division by a non-constant: ensure the denominator is non-zero (e.g. `.replace(0, np.nan)`).")
    if guarded_index or re.search(r"\.(?:iloc\[0\]|mode\(\)\[0\]|idxmax\(\)|idxmin\(\))", code):
        add("warning", "Positional/first-element access: check the data is non-empty first.")
    return issues


# =========================================================================== agents
PLANNER_SYSTEM = (
    "You are the Planner agent of Kinetix, an autonomous data analyst. You never write code. "
    "Given a user goal and dataset metadata, produce an ordered analytical plan of 4 to 6 steps. "
    "Each step must be answerable with pandas using only columns that exist. "
    "Always cover: data-quality and cleaning decisions, per-variable distributions including skewness and spread, "
    "relationships between variables, outliers, and one step specific to the user goal. "
    'Respond with valid JSON only (no markdown, no extra commentary): {"steps":[{"title":"...","description":"..."}]}'
)
CODER_SYSTEM = (
    "You are the Data Engineer agent of Kinetix. Write pandas code that executes the plan. Rules: "
    "`df` (DataFrame), `pd`, `np` and an empty dict `results` already exist. No imports, no file or network access, "
    "no plotting, no printing. Store the output of every plan step in `results[<step title>]` as a small DataFrame "
    "(<= 20 rows), Series, dict or scalar. Guard against empty data, NaN, missing columns (`if col in df.columns`) and "
    "zero denominators (`den.replace(0, np.nan)`). Never mutate `df`; work on copies. Only reference columns that "
    "appear in the metadata. "
    "Go beyond means: for numeric columns compute skew, kurtosis, IQR and coefficient of variation; for categorical "
    "columns show top values with their share; compute the strongest correlations; when a categorical and a numeric "
    "column both exist compare group medians; handle missing data explicitly. "
    "Reply with exactly one ```python fenced block."
)
CRITIC_SYSTEM = (
    "You are the Critic/Verifier agent of Kinetix. Review pandas analysis code for logical flaws: divide-by-zero, "
    "missing NULL handling, empty groups or axes, wrong or non-existent columns, dtype misuse, and mismatch with "
    "the plan. Respond with valid JSON only: "
    '{"verdict":"approve"|"revise","issues":[{"severity":"blocker"|"warning","message":"..."}]}. '
    "Use 'blocker' only for flaws that would crash or give wrong results."
)
REPORT_SYSTEM = (
    "You are the report writer of Kinetix. Write a professional Markdown report using ONLY numbers present in the "
    "provided metadata, deep statistics and computed results; never invent figures. Start with a concise "
    "'## Key takeaways & next steps' section, followed by: ## Executive summary, "
    "## Key findings (every finding cites the number that supports it), ## Statistical interpretation (explicitly discuss "
    "skewness, spread, outliers and relationships, and what they mean for the analysis), ## Anomalies and risks, "
    "## Cleaning priorities (short, ordered), ## Recommended next steps. A deterministic 'Statistical breakdown' table "
    "and a 'Data-cleaning recommendations' table are appended automatically after your text, so refer to them instead of "
    "repeating the tables. Refer to charts as 'Chart N'. Maximum 800 words."
)


def _steps_text(steps: List[Dict[str, str]]) -> str:
    return "\n".join(f"{i}. {s['title']}: {s['description']}" for i, s in enumerate(steps, 1))


def _salvage_plan_steps(raw_text: str) -> List[Dict[str, str]]:
    """Extract complete step objects if JSON output was truncated mid-stream."""
    steps: List[Dict[str, str]] = []
    for m in re.finditer(
        r'\{\s*"title"\s*:\s*"((?:\\.|[^"\\])*)"\s*,\s*"description"\s*:\s*"((?:\\.|[^"\\])*)"\s*\}',
        raw_text,
        flags=re.S,
    ):
        try:
            title = json.loads(f'"{m.group(1)}"')
            desc = json.loads(f'"{m.group(2)}"')
        except json.JSONDecodeError:
            title, desc = m.group(1), m.group(2)
        if title.strip():
            steps.append({"title": title[:100], "description": desc[:400]})
        if len(steps) >= 6:
            break
    return steps


def _extract_steps_from_data(data: Any) -> List[Dict[str, str]]:
    raw = data.get("steps") if isinstance(data, dict) else data
    return [
        {"title": str(s.get("title", ""))[:100], "description": str(s.get("description", ""))[:400]}
        for s in (raw or [])[:6]
        if isinstance(s, dict) and s.get("title")
    ]


def plan_agent(goal: str, meta_json: str, preview: str) -> List[Dict[str, str]]:
    prompt = f"User goal: {goal}\n\nDataset metadata:\n{meta_json}\n\nFirst 10 rows:\n{preview}"
    raw_reply = call_llm(prompt, PLANNER_SYSTEM, json_mode=True, max_tokens=1500)
    try:
        steps = _extract_steps_from_data(parse_json(raw_reply))
        if steps:
            return steps
    except ValueError as exc:
        logger.warning("Planner JSON parse failed on first attempt (%s); salvaging or retrying.", exc)
        salvaged = _salvage_plan_steps(raw_reply)
        if len(salvaged) >= 3:
            return salvaged

    repair_prompt = (
        f"{prompt}\n\nReturn ONLY a single compact JSON object matching "
        '{"steps":[{"title":"Step title","description":"Short description"}]} with 4 to 6 steps.'
    )
    raw_retry = call_llm(repair_prompt, PLANNER_SYSTEM, json_mode=False, max_tokens=1500, temperature=0.0)
    try:
        steps = _extract_steps_from_data(parse_json(raw_retry))
        if steps:
            return steps
    except ValueError:
        salvaged = _salvage_plan_steps(raw_retry)
        if salvaged:
            return salvaged
    raise LLMUnavailable("Planner returned malformed JSON; switching to the local engine.")


def coder_agent(goal: str, steps: List[Dict[str, str]], meta_json: str, preview: str,
                feedback: Optional[List[str]] = None, previous_code: str = "") -> str:
    prompt = f"Goal: {goal}\n\nPlan:\n{_steps_text(steps)}\n\nMetadata:\n{meta_json}\n\nFirst 10 rows:\n{preview}"
    if feedback:
        prompt += (
            f"\n\nYour previous code:\n```python\n{truncate(previous_code, 4000)}\n```\n"
            "Fix these problems and return the full corrected code:\n- " + "\n- ".join(truncate(f, 400) for f in feedback)
        )
    return extract_code(call_llm(prompt, CODER_SYSTEM, max_tokens=3000))


def critic_agent(goal: str, steps: List[Dict[str, str]], code: str, meta_json: str) -> Dict[str, Any]:
    issues = static_critic(code)
    llm_reviewed = False
    try:
        prompt = (f"Goal: {goal}\n\nPlan:\n{_steps_text(steps)}\n\nColumns/metadata:\n{truncate(meta_json, 3000)}\n\n"
                  f"Code:\n```python\n{truncate(code, 5000)}\n```")
        data = parse_json(call_llm(prompt, CRITIC_SYSTEM, json_mode=True, max_tokens=900))
        if isinstance(data, dict):
            for item in (data.get("issues") or [])[:8]:
                if isinstance(item, dict) and item.get("message"):
                    sev = "blocker" if item.get("severity") == "blocker" else "warning"
                    issues.append({"severity": sev, "message": str(item["message"])[:300]})
            llm_reviewed = True
    except (LLMUnavailable, ValueError, TypeError, AttributeError) as exc:
        logger.info("Critic LLM review skipped: %s", exc)
    blockers = [i for i in issues if i["severity"] == "blocker"]
    return {"verdict": "revise" if blockers else "approve", "issues": issues, "llm_reviewed": llm_reviewed}


def report_agent(goal: str, steps: List[Dict[str, str]], meta_json: str, results: Dict[str, str],
                 charts: List[Dict[str, Any]], deep_json: str = "{}") -> str:
    chart_lines = "\n".join(f"Chart {c['number']}: {c['title']} - {c['description']}" for c in charts) or "No charts."
    result_text = truncate("\n\n".join(f"### {k}\n{v}" for k, v in results.items()), 6000) or "No computed results."
    prompt = (f"Goal: {goal}\n\nPlan:\n{_steps_text(steps)}\n\nMetadata:\n{meta_json}\n\n"
              f"Deep statistics (exact):\n{deep_json}\n\nComputed results:\n{result_text}\n\nCharts available:\n{chart_lines}")
    text = call_llm(prompt, REPORT_SYSTEM, max_tokens=3500).strip()
    if not text:
        raise LLMUnavailable("The report writer returned an empty response.")
    return text


# =========================================================================== deep statistics
def _r(x: Any, nd: int = 4) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(f) or np.isinf(f)) else round(f, nd)


def _f(v: Any) -> str:
    return "n/a" if v is None else fmt_num(v)


def skew_note(v: Optional[float]) -> str:
    if v is None:
        return "not measurable"
    side = "right" if v > 0 else "left"
    a = abs(v)
    if a < 0.5:
        return "approximately symmetric"
    if a < 1:
        return f"moderately {side}-skewed"
    if a < 2:
        return f"highly {side}-skewed"
    return f"extremely {side}-skewed"


def kurt_note(k: Optional[float]) -> str:
    if k is None:
        return ""
    if k > 3:
        return "heavy tails (more extreme values than a normal curve)"
    if k < -1:
        return "light tails (flat shape)"
    return "tails close to normal"


def corr_strength(r: float) -> str:
    a = abs(r)
    return "very strong" if a >= 0.9 else "strong" if a >= 0.7 else "moderate" if a >= 0.5 else "weak" if a >= 0.3 else "negligible"


def numeric_profile(series: pd.Series, col: str) -> Optional[Dict[str, Any]]:
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 3:
        return None
    mean, median = float(s.mean()), float(s.median())
    std = float(s.std())
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    varies = s.nunique() > 1
    skew = float(s.skew()) if varies else None
    kurt = float(s.kurt()) if varies and len(s) > 3 else None
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    return {
        "column": col, "count": int(len(s)), "mean": _r(mean), "median": _r(median), "std": _r(std),
        "min": _r(s.min()), "q1": _r(q1), "q3": _r(q3), "max": _r(s.max()), "iqr": _r(iqr),
        "cv_pct": _r(abs(std / mean) * 100, 2) if mean else None,
        "skew": _r(skew, 3), "skew_note": skew_note(_r(skew, 3)),
        "kurtosis": _r(kurt, 3), "kurt_note": kurt_note(_r(kurt, 3)),
        "iqr_outliers": n_out, "outlier_pct": _r(n_out / len(s) * 100, 2),
    }


def cleaning_recommendations(profile: Dict[str, Any], numeric_rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    recs: List[Dict[str, str]] = []
    num = {r["column"]: r for r in numeric_rows}
    uniq = {c["name"]: c["unique"] for c in profile["columns"]}
    rows = profile["shape"]["rows"]

    def add(priority: str, area: str, column: str, action: str, reason: str) -> None:
        recs.append({"priority": priority, "area": area, "column": column, "action": action, "reason": reason})

    for col, m in sorted(profile["missing"].items(), key=lambda kv: -kv[1]["pct"]):
        pct = m["pct"]
        if pct > 50:
            add("High", "Missing values", col, "Drop the column, or source it again", f"{pct:.1f}% of values are missing, too many to impute reliably.")
        elif pct > 30:
            add("High", "Missing values", col, "Impute with a model-based method and add a missing-indicator flag",
                f"{pct:.1f}% missing; a simple fill would distort the distribution.")
        elif col in num:
            skewed = num[col]["skew"] is not None and abs(num[col]["skew"]) >= 0.5
            add("Medium" if pct >= 5 else "Low", "Missing values", col,
                "Impute with the median" if skewed else "Impute with the mean (or median)",
                f"{pct:.1f}% missing; the column is {num[col]['skew_note']}, so the "
                + ("median resists the long tail." if skewed else "mean is a fair centre."))
        else:
            add("Medium" if pct >= 5 else "Low", "Missing values", col,
                "Impute with the mode or an explicit 'Unknown' category", f"{pct:.1f}% missing in a categorical column.")

    dup = profile["duplicates"]
    if dup["count"]:
        add("High" if dup["pct"] >= 5 else "Medium", "Duplicates", "(all columns)",
            "Drop exact duplicate rows after confirming they are not legitimate repeats",
            f"{dup['count']:,} rows ({dup['pct']:.2f}%) repeat another row exactly.")
    for col in profile["constant_columns"]:
        add("Medium", "Constant column", col, "Drop the column", "It holds a single value, so it carries no information.")
    for col, info in profile["categorical"].items():
        if info["high_cardinality"]:
            add("Medium", "Identifier-like", col, "Exclude from modelling, or keep only as a row key",
                f"{info['unique']:,} distinct values; nearly every row is unique.")
    for r in numeric_rows:
        if r["skew"] is not None and abs(r["skew"]) >= 1:
            add("Medium", "Skewed distribution", r["column"],
                "Apply a log1p transform" if (r["min"] or 0) >= 0 else "Apply a Yeo-Johnson transform",
                f"{r['skew_note'].capitalize()} (skew = {r['skew']}), which can distort linear models and averages.")
        if (r["outlier_pct"] or 0) >= 5:
            add("High" if r["outlier_pct"] >= 10 else "Medium", "Outliers", r["column"],
                "Investigate, then cap at the IQR fences (winsorise) rather than deleting",
                f"{r['iqr_outliers']:,} values ({r['outlier_pct']}%) lie beyond 1.5 x IQR.")
        if uniq.get(r["column"], 99) <= 10 and rows >= 50:
            add("Low", "Type check", r["column"], "Consider treating it as categorical", f"Only {uniq[r['column']]} distinct values across {rows:,} rows.")
    an = profile["anomalies"]
    if an.get("status") == "ok" and an.get("count"):
        add("Medium", "Anomalies", "(several columns)", "Review the rows flagged by Isolation Forest before deleting or capping",
            f"{an['count']:,} rows ({an['pct']:.2f}%) look unusual across several columns at once.")

    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(recs, key=lambda r: order[r["priority"]])[:30]


def deep_stats(df: pd.DataFrame, profile: Dict[str, Any], max_numeric: int = 20) -> Dict[str, Any]:
    """Exact per-variable statistics, interpretation notes and cleaning advice. Pure pandas, no LLM."""
    numeric_rows: List[Dict[str, Any]] = []
    for col in profile["numeric_columns"][:max_numeric]:
        if col in df.columns:
            row = numeric_profile(df[col], col)
            if row:
                numeric_rows.append(row)

    corr_rows: List[Dict[str, Any]] = []
    cols = [c for c in profile["numeric_columns"] if c in df.columns]
    if len(cols) >= 2:
        num = df[cols].replace([np.inf, -np.inf], np.nan)
        num = num.loc[:, num.nunique() > 1].iloc[:, :30]
        if num.shape[1] >= 2:
            corr = num.corr()
            lower = corr.where(np.tril(np.ones(corr.shape, dtype=bool), k=-1)).stack()
            for (a, b), v in lower.reindex(lower.abs().sort_values(ascending=False).index).head(8).items():
                corr_rows.append({
                    "a": a,
                    "b": b,
                    "r": _r(v, 3),
                    "strength": corr_strength(float(v)),
                    "direction": "positive" if v > 0 else "negative",
                })

    cat_rows: List[Dict[str, Any]] = []
    for col, info in list(profile["categorical"].items())[:12]:
        n = max(profile["shape"]["rows"] - profile["missing"].get(col, {}).get("count", 0), 1)
        top = info["top"][0] if info.get("top") else None
        cat_rows.append({
            "column": col,
            "unique": info["unique"],
            "high_cardinality": info["high_cardinality"],
            "top_value": top["value"] if top else "n/a",
            "top_pct": _r((top["count"] / n) * 100, 1) if top else None,
        })

    return {
        "numeric": numeric_rows,
        "correlations": corr_rows,
        "categorical": cat_rows,
        "cleaning": cleaning_recommendations(profile, numeric_rows),
    }


def deep_stats_prompt(ds: Dict[str, Any]) -> str:
    return truncate(json.dumps(ds, default=str), 4500)


def stats_section_md(ds: Dict[str, Any]) -> List[str]:
    lines: List[str] = ["## Statistical breakdown"]
    num_rows = ds.get("numeric") or []
    if num_rows:
        lines.append("### Numeric distributions")
        lines.append("| Column | Mean | Median | SD | IQR | Skew | Outliers |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- | ---: |")
        for r in num_rows[:15]:
            lines.append(
                f"| `{r['column']}` | {_f(r['mean'])} | {_f(r['median'])} | {_f(r['std'])} | "
                f"{_f(r['iqr'])} | {r['skew_note']} ({_f(r['skew'])}) | {fmt_num(r['iqr_outliers'])} ({_f(r['outlier_pct'])}%) |"
            )

    corr_rows = ds.get("correlations") or []
    if corr_rows:
        lines.extend(["", "### Strongest numeric correlations"])
        for c in corr_rows[:6]:
            lines.append(f"- **`{c['a']}`** & **`{c['b']}`**: `r = {_f(c['r'])}` ({c['strength']}, {c['direction']})")

    cat_rows = ds.get("categorical") or []
    if cat_rows:
        lines.extend(["", "### Categorical highlights"])
        for c in cat_rows[:8]:
            lines.append(
                f"- **`{c['column']}`**: {fmt_num(c['unique'])} unique values; top value `{c['top_value']}` ({_f(c['top_pct'])}%)"
            )
    return lines


def cleaning_section_md(ds: Dict[str, Any]) -> List[str]:
    recs = ds.get("cleaning") or []
    lines: List[str] = ["## Data-cleaning recommendations"]
    if not recs:
        lines.append("No major cleaning issues detected in the current profile.")
        return lines
    lines.append("| Priority | Area | Column | Recommended action | Rationale |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in recs[:15]:
        lines.append(
            f"| {r['priority']} | {r['area']} | `{r['column']}` | {r['action']} | {r['reason']} |"
        )
    return lines


def local_plan(goal: str, profile: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {"title": "Profile data quality", "description": "Check missing values, duplicates, constant columns and the hygiene score."},
        {"title": "Summarise distributions", "description": "Describe numeric columns and flag heavy skew."},
        {"title": "Find relationships", "description": "Rank the strongest pairwise correlations."},
        {"title": "Detect anomalies", "description": "Combine Isolation Forest and IQR outlier counts."},
        {"title": "Profile categories", "description": "List the most frequent values of categorical columns."},
        {"title": "Goal focus", "description": truncate(goal, 200)},
    ]


def build_local_report(df: pd.DataFrame, profile: Dict[str, Any], goal: str,
                       charts: List[Dict[str, Any]], reason: str) -> str:
    ds = deep_stats(df, profile)
    shape = profile.get("shape", {"rows": len(df), "columns": df.shape[1]})
    rows_n = shape.get("rows", len(df))
    cols_n = shape.get("columns", df.shape[1])
    total_missing = profile.get("total_missing", profile.get("missing_total", int(df.isna().sum().sum())))
    dup_info = profile.get("duplicates", {})
    dup_count = dup_info.get("count", 0)
    dup_pct = dup_info.get("pct", 0.0)
    hygiene = profile.get("hygiene", {})
    an = profile.get("anomalies", {})

    num_rows = ds.get("numeric") or []
    cat_rows = ds.get("categorical") or []
    corr_rows = ds.get("correlations") or []
    corr_top = corr_rows[0] if corr_rows else None
    skewed_cols = [r["column"] for r in num_rows if r.get("skew") is not None and abs(r["skew"]) >= 1]
    outlier_cols = [r for r in num_rows if (r.get("outlier_pct") or 0) >= 5]
    missing_cols = sorted(profile.get("missing", {}).items(), key=lambda kv: -kv[1].get("pct", 0))

    lines = [
        "## Key takeaways & next steps",
        f"- **Dataset footprint:** **{fmt_num(rows_n)}** rows × **{fmt_num(cols_n)}** columns "
        f"({len(profile.get('numeric_columns', []))} numeric, {len(profile.get('categorical_columns', []))} categorical, "
        f"{len(profile.get('datetime_columns', []))} datetime).",
        f"- **Data hygiene:** Score **{hygiene.get('score', 'n/a')}/100** (Grade **{hygiene.get('grade', 'n/a')}**) with "
        f"**{fmt_num(total_missing)}** missing cells ({_f(profile.get('missing_pct_overall', 0))}%) and "
        f"**{fmt_num(dup_count)}** duplicate rows ({_f(dup_pct)}%).",
    ]
    if corr_top:
        lines.append(
            f"- **Strongest relationship:** `{corr_top['a']}` and `{corr_top['b']}` exhibit a {corr_top['strength']} "
            f"{corr_top['direction']} linear correlation (`r = {_f(corr_top['r'])}`)."
        )
    if skewed_cols:
        lines.append(
            f"- **Distribution skew:** {len(skewed_cols)} numeric column(s) ({', '.join(f'`{c}`' for c in skewed_cols[:5])}) "
            "show substantial skewness and benefit from median-based summaries or power transforms."
        )
    if an.get("status") == "ok":
        lines.append(
            f"- **Multivariate anomalies:** Isolation Forest flagged **{fmt_num(an.get('count', 0))}** rows "
            f"({_f(an.get('pct'))}%) as unusual across numeric features."
        )
    lines.append("- **Next steps:** Prioritize high-severity cleaning items in the recommendations table, inspect flagged anomalies, and explore follow-up slices in Q&A.")

    lines.extend([
        "",
        "## Executive summary",
        f"This report was generated by Kinetix's deterministic **local pandas engine** ({reason}). "
        "Every metric, distribution statistic, correlation, and anomaly count below was computed directly from your uploaded dataset.",
        "",
        "## Key findings",
    ])
    if num_rows:
        high_cv = max(num_rows, key=lambda r: r.get("cv_pct") or 0)
        lines.append(
            f"- **Numeric spread:** Across **{len(num_rows)}** profiled numeric columns, `{high_cv['column']}` shows the widest relative dispersion "
            f"(CV = **{_f(high_cv.get('cv_pct'))}%**, IQR = **{_f(high_cv.get('iqr'))}**)."
        )
    if cat_rows:
        top_cat = cat_rows[0]
        lines.append(
            f"- **Categorical concentration:** `{top_cat['column']}` has **{fmt_num(top_cat['unique'])}** distinct values; "
            f"the leading category `{top_cat['top_value']}` accounts for **{_f(top_cat['top_pct'])}%** of non-null rows."
        )
    if missing_cols:
        worst_col, worst_info = missing_cols[0]
        lines.append(
            f"- **Missingness concentration:** **{len(missing_cols)}** column(s) have missing entries; "
            f"`{worst_col}` is highest at **{fmt_num(worst_info.get('count', 0))}** missing ({_f(worst_info.get('pct'))}%)."
        )
    else:
        lines.append("- **Completeness:** Zero missing cells were detected across all columns.")

    if charts:
        chart_refs = ", ".join(f"Chart {c['number']} ({c['title']})" for c in charts)
        lines.append(f"- **Diagnostic visuals:** Review {chart_refs} below for visual confirmation of distributions, correlations, and outliers.")

    outlier_names = ", ".join(f"`{r['column']}`" for r in outlier_cols[:4])
    lines.extend([
        "",
        "## Statistical interpretation",
        (
            f"Skewness exceeds `|1.0|` in **{len(skewed_cols)}** numeric column(s), meaning averages can be pulled toward long tails "
            "while medians and IQRs remain more representative."
            if skewed_cols
            else "Numeric columns show relatively balanced symmetry (`|skew| < 1.0`), so means and standard deviations track central tendency reliably."
        ),
        (
            f" Additionally, **{len(outlier_cols)}** column(s) exceed 5% IQR outliers ({outlier_names})."
            if outlier_cols
            else " Per-column IQR outlier rates remain below 5% across profiled numeric features."
        ),
        "",
        "## Anomalies and risks",
        (
            f"Isolation Forest evaluated **{len(an.get('analyzed_columns', []))}** numeric features and flagged "
            f"**{fmt_num(an.get('count', 0))}** rows (**{_f(an.get('pct'))}%**) as multivariate anomalies."
            if an.get("status") == "ok"
            else f"Multivariate anomaly detection status: {an.get('status', 'skipped')} ({an.get('reason', 'insufficient numeric variance')})."
        ),
        "",
        "## Recommended next steps",
        f"Address high-priority cleaning items first, verify whether flagged outliers represent genuine extremes or data-entry errors, "
        f"and focus deeper modeling on your goal: *{goal}*.",
        "",
    ])
    lines.extend(stats_section_md(ds))
    lines.append("")
    lines.extend(cleaning_section_md(ds))
    return "\n".join(lines)


def _llm_pipeline(df: pd.DataFrame, profile: Dict[str, Any], goal: str,
                  charts: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    meta_json = truncate(json.dumps(compact_metadata(profile), default=str), 6000)
    preview = md_table(df.head(10), max_rows=10, max_cols=12)
    ds = deep_stats(df, profile)
    deep_json = deep_stats_prompt(ds)

    yield {"type": "status", "stage": "planner", "message": "Planner is breaking the goal into steps"}
    steps = plan_agent(goal, meta_json, preview)
    yield {"type": "plan", "steps": steps, "engine": "gemini"}

    yield {"type": "status", "stage": "coder", "message": "Coder is writing the pandas analysis"}
    code = coder_agent(goal, steps, meta_json, preview)
    yield {"type": "code", "code": code}

    critic: Dict[str, Any] = {"verdict": "approve", "issues": []}
    for round_no in (1, 2):
        yield {"type": "status", "stage": "critic", "message": f"Critic is verifying the code (round {round_no})"}
        critic = critic_agent(goal, steps, code, meta_json)
        yield {"type": "critic", "round": round_no, **critic}
        blockers = [i["message"] for i in critic["issues"] if i["severity"] == "blocker"]
        if not blockers or round_no == 2:
            break
        yield {"type": "status", "stage": "coder", "message": "Coder is revising the code after review"}
        code = coder_agent(goal, steps, meta_json, preview, feedback=blockers, previous_code=code)
        yield {"type": "code", "code": code}

    yield {"type": "status", "stage": "executor", "message": "Running the analysis in the guarded executor"}
    outcome = execute_analysis(code, df)
    if not outcome["ok"]:
        yield {"type": "status", "stage": "executor", "message": f"Execution failed ({outcome['error']}); asking the Coder to repair it"}
        code = coder_agent(goal, steps, meta_json, preview, feedback=[outcome["error"]], previous_code=code)
        yield {"type": "code", "code": code}
        outcome = execute_analysis(code, df)

    if outcome["ok"]:
        yield {"type": "results", "results": outcome["results"]}
    else:
        yield {"type": "warning", "message": f"Generated code could not run ({outcome['error']}). The report uses profile statistics only."}

    yield {"type": "status", "stage": "report", "message": "Writing the report"}
    markdown = report_agent(goal, steps, meta_json, outcome.get("results", {}), charts, deep_json)
    markdown += "\n\n" + "\n".join(stats_section_md(ds) + [""] + cleaning_section_md(ds))
    yield {"type": "report", "markdown": markdown, "engine": "gemini", "plan": steps, "code": code,
           "critic": critic, "fallback_reason": ""}


def run_analysis(df: pd.DataFrame, profile: Dict[str, Any], goal: str,
                 charts: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    goal = (goal or "").strip() or DEFAULT_GOAL
    try:
        yield from _llm_pipeline(df, profile, goal, charts)
        return
    except LLMUnavailable as exc:
        reason = str(exc)
    except json.JSONDecodeError as exc:
        logger.warning("LLM pipeline JSON decode error: %s", exc)
        reason = "AI response returned malformed JSON."
    except Exception as exc:
        logger.exception("LLM pipeline failed")
        reason = f"Unexpected AI pipeline error ({type(exc).__name__})."

    yield {"type": "fallback", "reason": reason, "message": "AI provider unavailable - switching to the local engine."}
    yield {"type": "status", "stage": "local", "message": "Computing the report locally with pandas"}
    steps = local_plan(goal, profile)
    yield {"type": "plan", "steps": steps, "engine": "local"}
    markdown = build_local_report(df, profile, goal, charts, reason)
    yield {"type": "report", "markdown": markdown, "engine": "local", "plan": steps, "code": "",
           "critic": None, "fallback_reason": reason}


# =========================================================================== Q&A
def _find_columns(question: str, columns: List[str]) -> List[str]:
    """Return all columns referenced in the question, ordered by appearance / specificity."""
    q_low = question.lower()
    found: List[Tuple[int, str]] = []
    seen = set()

    for c in sorted(columns, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(c.lower())}\b", q_low)
        if m and c not in seen:
            found.append((m.start(), c))
            seen.add(c)

    q_norm = re.sub(r"[^a-z0-9]+", " ", q_low).strip()
    for c in sorted(columns, key=len, reverse=True):
        if c in seen:
            continue
        c_norm = re.sub(r"[^a-z0-9]+", " ", c.lower()).strip()
        if c_norm and re.search(rf"\b{re.escape(c_norm)}\b", q_norm):
            found.append((q_norm.find(c_norm), c))
            seen.add(c)

    if not found:
        tokens = [w for w in re.findall(r"[a-z0-9_]+", q_low) if len(w) > 2]
        for tok in tokens:
            matches = get_close_matches(tok, columns, n=1, cutoff=0.75)
            if matches and matches[0] not in seen:
                found.append((q_low.find(tok), matches[0]))
                seen.add(matches[0])

    found.sort(key=lambda item: item[0])
    return [c for _, c in found]


def _find_column(question: str, columns: List[str]) -> Optional[str]:
    cols = _find_columns(question, columns)
    return cols[0] if cols else None


def _local_qa(df: pd.DataFrame, profile: Dict[str, Any], question: str, report_md: str = "") -> str:
    q = question.lower().strip()
    cols_mentioned = _find_columns(question, list(df.columns))
    col = cols_mentioned[0] if cols_mentioned else None
    hygiene = profile.get("hygiene", {})
    an = profile.get("anomalies", {})
    total_missing = profile.get("total_missing", profile.get("missing_total", int(df.isna().sum().sum())))
    dup_info = profile.get("duplicates", {})
    dup_count = dup_info.get("count", int(df.duplicated().sum()))
    ds = deep_stats(df, profile)

    # 1. Grouped comparison if two columns are mentioned (one categorical/low-card, one numeric)
    if len(cols_mentioned) >= 2:
        c1, c2 = cols_mentioned[0], cols_mentioned[1]
        n1 = pd.to_numeric(df[c1], errors="coerce")
        n2 = pd.to_numeric(df[c2], errors="coerce")
        c1_num = n1.notna().sum() > max(len(df) * 0.5, 1) and df[c1].nunique() > 10
        c2_num = n2.notna().sum() > max(len(df) * 0.5, 1) and df[c2].nunique() > 10

        if c1_num and not c2_num:
            num_col, grp_col = c1, c2
        elif c2_num and not c1_num:
            num_col, grp_col = c2, c1
        else:
            num_col, grp_col = None, None

        if num_col and grp_col and df[grp_col].nunique(dropna=True) <= 20:
            tmp = pd.DataFrame({grp_col: df[grp_col].fillna("Missing").astype(str), num_col: pd.to_numeric(df[num_col], errors="coerce")}).dropna(subset=[num_col])
            if not tmp.empty:
                grp = (
                    tmp.groupby(grp_col)[num_col]
                    .agg(count="count", mean="mean", median="median", min="min", max="max")
                    .sort_values("mean", ascending=False)
                    .head(10)
                    .reset_index()
                )
                return f"**`{num_col}` grouped by `{grp_col}`:**\n\n{md_table(grp, max_rows=10)}"

        if c1_num and c2_num:
            pair_df = pd.DataFrame({c1: n1, c2: n2}).dropna()
            if len(pair_df) >= 3:
                r = float(pair_df[c1].corr(pair_df[c2]))
                return (
                    f"**Relationship between `{c1}` and `{c2}`** (n = **{fmt_num(len(pair_df))}**):\n\n"
                    f"- **Pearson correlation (`r`):** **{_f(_r(r, 4))}** ({corr_strength(r)}, {'positive' if r >= 0 else 'negative'})\n"
                    f"- **`{c1}` mean / median:** **{fmt_num(pair_df[c1].mean())}** / **{fmt_num(pair_df[c1].median())}**\n"
                    f"- **`{c2}` mean / median:** **{fmt_num(pair_df[c2].mean())}** / **{fmt_num(pair_df[c2].median())}**"
                )

    # 2. Dataset-level structural questions
    if any(k in q for k in ["row count", "how many rows", "number of rows", "total rows", "shape", "size"]):
        return (
            f"The dataset contains **{fmt_num(len(df))}** rows and **{fmt_num(df.shape[1])}** columns "
            f"(**{len(profile.get('numeric_columns', []))}** numeric, "
            f"**{len(profile.get('categorical_columns', []))}** categorical, "
            f"**{len(profile.get('datetime_columns', []))}** datetime)."
        )

    if any(k in q for k in ["how many columns", "number of columns", "list columns", "what columns", "which columns", "schema", "dtypes", "data types"]):
        rows_md = [
            "| Column | Type | Non-null | Missing | Unique |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for c_info in profile.get("columns", [])[:25]:
            rows_md.append(
                f"| `{c_info['name']}` | `{c_info['dtype']}` | {fmt_num(c_info['non_null'])} | "
                f"{fmt_num(c_info['missing'])} ({_f(c_info['missing_pct'])}%) | {fmt_num(c_info['unique'])} |"
            )
        suffix = f"\n\n_Showing 25 of {df.shape[1]} columns._" if df.shape[1] > 25 else ""
        return f"The dataset has **{fmt_num(df.shape[1])}** columns:\n\n" + "\n".join(rows_md) + suffix

    if any(k in q for k in ["hygiene", "quality", "clean", "recommend"]):
        recs = ds.get("cleaning") or []
        lines = [
            f"- **Hygiene Score:** **{hygiene.get('score', 'n/a')}/100** (Grade **{hygiene.get('grade', 'n/a')}**)",
            f"- **Missing cells:** **{fmt_num(total_missing)}** ({_f(profile.get('missing_pct_overall', 0))}%)",
            f"- **Duplicate rows:** **{fmt_num(dup_count)}** ({_f(dup_info.get('pct', 0))}%)",
        ]
        if recs:
            lines.append("\n**Top cleaning priorities:**\n")
            lines.append("| Priority | Column | Action |")
            lines.append("| --- | --- | --- |")
            for r in recs[:6]:
                lines.append(f"| {r['priority']} | `{r['column']}` | {r['action']} |")
        return "\n".join(lines)

    if any(k in q for k in ["duplicat"]):
        return f"There are **{fmt_num(dup_count)}** exact duplicate rows (**{_f(dup_info.get('pct', 0))}%** of {fmt_num(len(df))} rows)."

    if any(k in q for k in ["anomal", "outlier"]):
        lines = [
            f"- **Isolation Forest anomalies:** **{fmt_num(an.get('count', 0))}** rows (**{_f(an.get('pct', 0))}%**) flagged.",
        ]
        iqr_out = an.get("iqr_outliers") or {}
        if iqr_out:
            lines.append("\n**Columns with IQR outliers:**\n")
            lines.append("| Column | IQR Outliers |")
            lines.append("| --- | ---: |")
            for k, v in list(iqr_out.items())[:8]:
                lines.append(f"| `{k}` | {fmt_num(v)} |")
        return "\n".join(lines)

    if col is None and any(k in q for k in ["missing", "null", "nan", "empty"]):
        miss = profile.get("missing", {})
        if not miss:
            return "There are **0** missing values across all columns."
        lines = [
            f"Total missing cells: **{fmt_num(total_missing)}** ({_f(profile.get('missing_pct_overall', 0))}%).\n",
            "| Column | Missing count | Missing % |",
            "| --- | ---: | ---: |",
        ]
        for k, v in sorted(miss.items(), key=lambda kv: -kv[1].get("count", 0))[:12]:
            lines.append(f"| `{k}` | {fmt_num(v['count'])} | {_f(v['pct'])}% |")
        return "\n".join(lines)

    # 3. Column-specific questions
    if col is not None:
        s = df[col]
        if any(k in q for k in ["missing", "null", "nan"]):
            miss = int(s.isna().sum())
            pct = (miss / max(len(s), 1)) * 100
            return f"`{col}` has **{fmt_num(miss)}** missing values (**{pct:.2f}%** of {fmt_num(len(s))} rows)."

        if any(k in q for k in ["correlat", "relationship", "related"]) and col in profile.get("numeric_columns", []):
            num_cols = [c for c in profile.get("numeric_columns", []) if c in df.columns and df[c].nunique(dropna=True) > 1]
            if len(num_cols) >= 2 and col in num_cols:
                corrs = df[num_cols].corr()[col].drop(index=col).dropna()
                top_c = corrs.reindex(corrs.abs().sort_values(ascending=False).index).head(6)
                if not top_c.empty:
                    lines = [f"**Strongest correlations with `{col}`:**\n", "| Feature | Pearson `r` | Strength |", "| --- | ---: | --- |"]
                    for feat, val in top_c.items():
                        lines.append(f"| `{feat}` | {_f(_r(val, 4))} | {corr_strength(float(val))} ({'positive' if val >= 0 else 'negative'}) |")
                    return "\n".join(lines)

        num_s = pd.to_numeric(s, errors="coerce").dropna()
        is_numeric_col = _is_numeric_series(s) or (len(num_s) > 0 and len(num_s) >= max(1, s.notna().sum() * 0.8))

        if any(k in q for k in ["unique", "distinct", "categories", "top value", "value counts"]) or not is_numeric_col:
            vc = s.dropna().astype(str).value_counts().head(8)
            lines = [
                f"`{col}` has **{fmt_num(s.nunique(dropna=True))}** unique non-null values and **{fmt_num(int(s.isna().sum()))}** missing.",
                "",
                "| Value | Count | Share |",
                "| --- | ---: | ---: |",
            ]
            denom = max(int(s.notna().sum()), 1)
            for k, v in vc.items():
                lines.append(f"| `{str(k)[:40]}` | {fmt_num(v)} | {v / denom * 100:.1f}% |")
            return "\n".join(lines)

        if len(num_s) > 0:
            if any(k in q for k in ["minimum", "min", "lowest", "smallest"]):
                return f"The minimum value of **`{col}`** is **{fmt_num(num_s.min())}**."
            if any(k in q for k in ["maximum", "max", "highest", "largest"]):
                return f"The maximum value of **`{col}`** is **{fmt_num(num_s.max())}**."
            if any(k in q for k in ["average", "mean", "avg"]):
                return f"The mean of **`{col}`** is **{fmt_num(num_s.mean())}** (median: **{fmt_num(num_s.median())}**)."
            if "median" in q:
                return f"The median of **`{col}`** is **{fmt_num(num_s.median())}** (IQR: **{fmt_num(num_s.quantile(0.75) - num_s.quantile(0.25))}**)."
            if any(k in q for k in ["std", "standard deviation"]):
                return f"The standard deviation of **`{col}`** is **{fmt_num(num_s.std())}**."
            if "skew" in q:
                sk = _r(num_s.skew(), 3) if len(num_s) > 2 else None
                return f"The skewness of **`{col}`** is **{_f(sk)}** ({skew_note(sk)})."

            q1, med, q3 = float(num_s.quantile(0.25)), float(num_s.median()), float(num_s.quantile(0.75))
            iqr = q3 - q1
            sk = _r(num_s.skew(), 3) if len(num_s) > 2 else None
            return (
                f"**Summary for `{col}`** (n = {fmt_num(len(num_s))}, missing = {fmt_num(int(s.isna().sum()))}):\n\n"
                "| Metric | Value |\n| --- | ---: |\n"
                f"| Min | {fmt_num(num_s.min())} |\n"
                f"| Q1 (25%) | {fmt_num(q1)} |\n"
                f"| Median (50%) | {fmt_num(med)} |\n"
                f"| Mean | {fmt_num(num_s.mean())} |\n"
                f"| Q3 (75%) | {fmt_num(q3)} |\n"
                f"| Max | {fmt_num(num_s.max())} |\n"
                f"| Std Dev | {fmt_num(num_s.std())} |\n"
                f"| IQR | {fmt_num(iqr)} |\n"
                f"| Skewness | {_f(sk)} ({skew_note(sk)}) |"
            )

    # 4. Correlations
    if any(k in q for k in ["correlat", "relationship", "related"]):
        pairs = ds.get("correlations") or []
        if pairs:
            lines = ["**Strongest numeric correlations:**\n", "| Pair | Pearson `r` | Strength |", "| --- | ---: | --- |"]
            for p in pairs[:8]:
                lines.append(f"| `{p['a']}` & `{p['b']}` | {_f(p['r'])} | {p['strength']} ({p['direction']}) |")
            return "\n".join(lines)
        return "Fewer than two varying numeric columns exist, so pairwise correlation cannot be computed."

    # 5. General summary / takeaways / fallback
    corr_top = (ds.get("correlations") or [None])[0]
    lines = [
        f"**Dataset overview:** **{fmt_num(len(df))}** rows × **{fmt_num(df.shape[1])}** columns · "
        f"Hygiene **{hygiene.get('score', 'n/a')}/100** (Grade **{hygiene.get('grade', 'n/a')}**).",
        "",
        f"- **Missing cells:** {fmt_num(total_missing)} ({_f(profile.get('missing_pct_overall', 0))}%)",
        f"- **Duplicates:** {fmt_num(dup_count)} ({_f(dup_info.get('pct', 0))}%)",
        f"- **Anomalies:** {fmt_num(an.get('count', 0))} ({_f(an.get('pct', 0))}%)",
    ]
    if corr_top:
        lines.append(f"- **Top correlation:** `{corr_top['a']}` & `{corr_top['b']}` (`r = {_f(corr_top['r'])}`)")
    if report_md and any(k in q for k in ["report", "takeaway", "insight", "finding", "summar", "overview"]):
        lines.append("\nYou can also inspect specific columns (e.g., *\"Compare `MonthlyCharges` by `Churn`\"*, *\"What are the top categories?\"*, or *\"Show missing values\"*).")
    else:
        lines.append("\nTry asking about a specific column, grouped comparisons (e.g. *\"mean of X by Y\"*), correlations, missing values, or anomalies.")
    return "\n".join(lines)


def _is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def answer_question(df: pd.DataFrame, profile: Dict[str, Any], question: str, report_md: str = "") -> Dict[str, Any]:
    local_fact = _local_qa(df, profile, question, report_md)
    if not llm_configured():
        return {"answer": local_fact, "engine": "local", "fallback_reason": "GEMINI_API_KEY is not configured."}

    ds = deep_stats(df, profile)
    meta_json = truncate(json.dumps(compact_metadata(profile), default=str), 3500)
    prompt = (
        f"User question: {question}\n\n"
        f"Exact pandas computation:\n{local_fact}\n\n"
        f"Dataset metadata:\n{meta_json}\n\n"
        f"Deep statistics:\n{deep_stats_prompt(ds)}\n\n"
        f"Analysis report & recent conversation:\n{truncate(report_md, 3500)}"
    )
    system = (
        "You are Kinetix's data Q&A assistant. Answer the user's question accurately using ONLY the provided exact "
        "pandas computations, metadata, deep statistics, and report context; never fabricate numbers. "
        "Format every reply cleanly in GitHub-flavored Markdown: use short paragraphs, concise bullet points with "
        "**bold** metrics, `backticks` for column names, and compact Markdown tables when comparing multiple values or features."
    )
    try:
        answer = call_llm(prompt, system=system, max_tokens=1000).strip()
        if answer:
            return {"answer": answer, "engine": resolve_gemini_model(), "fallback_reason": ""}
    except LLMUnavailable as exc:
        return {"answer": local_fact, "engine": "local", "fallback_reason": str(exc)}
    except Exception as exc:
        logger.warning("Q&A LLM call failed unexpectedly: %s", exc)
        return {"answer": local_fact, "engine": "local", "fallback_reason": f"{type(exc).__name__}"}
    return {"answer": local_fact, "engine": "local", "fallback_reason": ""}