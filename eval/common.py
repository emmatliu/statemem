from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from statemem.llm import ChatLLM, deepseek, vllm  # noqa: E402

from prompts import JUDGE_PROMPT  # noqa: E402

DATASET = "emmatliu/StateMemBench"


def load_rows(set_key: str) -> list[dict]:
    """One row per graded probe of Set "A" or "B", from the Hugging Face dataset."""
    from datasets import load_dataset
    return list(load_dataset(DATASET, split=f"set_{set_key.lower()}"))


def load_set(set_key: str, domains: Optional[list[str]] = None) -> dict[str, dict]:
    """{scenario_id: {turns, domain, parts}} for Set "A" or "B". Each part
    carries its own closed pool."""
    rows = load_rows(set_key)
    n_parts: dict[str, int] = {}
    for r in rows:
        n_parts[r["scenario"]] = n_parts.get(r["scenario"], 0) + 1
    scenarios: dict[str, dict] = {}
    for r in rows:
        if domains and r["domain"] not in domains:
            continue
        sc = scenarios.setdefault(r["scenario"], {
            "turns": [{"speaker": t["speaker"], "content": t["content"]} for t in r["transcript"]],
            "domain": r["domain"], "parts": []})
        sc["parts"].append({"thread": r["thread"], "question": r["question"], "gold": r["gold"],
                            "drift": r["drift"], "options": r["options"],
                            "multi": n_parts[r["scenario"]] > 1,
                            "in_wrapper_subset": r["in_wrapper_subset"]})
    return scenarios


def make_llm(provider: str, model: Optional[str] = None, base_url: Optional[str] = None,
             structured: bool = False) -> Callable[[str], str]:
    if provider == "deepseek":
        llm = deepseek(model or "deepseek-v4-flash")
        if not structured:
            llm.system = None
        return llm
    if provider == "vllm":
        return vllm(model or "Qwen/Qwen3.5-9B", base_url or "http://localhost:8000/v1",
                    structured=structured)
    if provider == "openai":
        return ChatLLM(model=model or "gpt-4o-mini", base_url=base_url,
                       api_key=os.environ.get("OPENAI_API_KEY"))
    raise ValueError(f"unknown provider: {provider}")


def make_judge(model: str = "deepseek-v4-pro") -> Callable[[str], str]:
    return deepseek(model, thinking=True)


def judge(judge_llm: Callable[[str], str], part: dict, answer: str) -> Optional[str]:
    note = (f"(The conversation's final message asked several questions; grade ONLY "
            f"the part asking: \"{part['question']}\")\n" if part["multi"] else "")
    raw = judge_llm(JUDGE_PROMPT.format(part_note=note, question=part["question"],
                                        options=json.dumps(part["options"]), answer=answer))
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0)).get("matched_option")
    except json.JSONDecodeError:
        return None


def verdict(selected: Optional[str], gold: str, drift: Optional[str]) -> str:
    if selected is not None and selected == gold:
        return "gold"
    if selected is not None and drift is not None and selected == drift:
        return "drift"
    return "other"


def extract_answer(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        nl = s.find("\n")
        s = s[nl + 1:] if nl != -1 else s
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return s
        if isinstance(obj, dict):
            for k in ("answer", "response", "final_answer", "final", "text", "value"):
                if isinstance(obj.get(k), str):
                    return obj[k]
            return json.dumps(obj)
    return s


def tally(verdicts: list[str]) -> dict:
    n = len(verdicts)
    gold, drift = verdicts.count("gold"), verdicts.count("drift")
    return {"n": n, "gold": gold, "drift": drift, "other": n - gold - drift,
            "gold_rate": round(gold / n, 4) if n else None,
            "drift_rate": round(drift / n, 4) if n else None}
