"""
pop_validator.py — Prompt of Prompts (PoP) validator for cognitive layer prompts.

PoP = a meta-evaluation system that assesses the quality of a prompt
against a structured rubric. It uses the LLM Gateway V3 to run the evaluation.

Usage:
    uv run python pop_validator.py perception
    uv run python pop_validator.py decision
    uv run python pop_validator.py --both
    uv run python pop_validator.py --dump-json

The validator evaluates prompts on:
  1. Clarity          — Are instructions precise and unambiguous?
  2. Schema alignment — Does the prompt match the Pydantic output model?
  3. Tool coverage    — Are all relevant MCP tools described?
  4. Anti-patterns    — Does it avoid regex, free-form dicts, ambiguity?
  5. Boundary handling — Are edge cases (memory, empty history) handled?
  6. Loop convergence — Does it prevent infinite loops (for Decision)?
  7. Completeness     — Is every required field of the schema covered?
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

import httpx

import config
from logger_setup import setup_logging
from schemas import PopValidationResult, PopCriterion

logger = logging.getLogger("pop")

# ─── Prompts to validate ──────────────────────────────────────────────────────

# These are imported from the respective modules so we always validate
# the live prompts (not stale copies).
from perception import _PERCEPTION_SYSTEM as PERCEPTION_PROMPT
from decision import _DECISION_SYSTEM as DECISION_PROMPT

# ─── PoP meta-prompt ─────────────────────────────────────────────────────────

_POP_SYSTEM = """\
You are a Prompt Quality Evaluator (PoP — Prompt of Prompts).
Your job is to assess the quality of cognitive-layer prompts used in
a multi-layer AI agent system.

Evaluate the provided prompt on the following criteria, each scored 0-10:

  1. clarity             — Instructions are precise, unambiguous, and specific
  2. schema_alignment    — Output schema is fully explained and all fields covered
  3. tool_coverage       — All relevant tools/actions are listed with signatures
  4. anti_patterns       — Avoids regex, free-form dicts, vague instructions
  5. boundary_handling   — Edge cases handled (empty memory, max iterations, errors)
  6. loop_convergence    — Prevents infinite loops (for decision prompts)
  7. completeness        — Every constraint and rule needed is present

Also identify specific issues (weaknesses) and provide actionable recommendations.

A prompt passes if overall_score >= 7.5 and no single criterion scores below 6.0.

Respond ONLY with a valid JSON object matching this schema:
{
  "prompt_id": "<string>",
  "layer": "<perception|decision|action|memory>",
  "validation_timestamp": "<ISO datetime>",
  "overall_score": <float 0-10>,
  "criteria": {
    "clarity":           {"score": <float>, "note": "<string>"},
    "schema_alignment":  {"score": <float>, "note": "<string>"},
    "tool_coverage":     {"score": <float>, "note": "<string>"},
    "anti_patterns":     {"score": <float>, "note": "<string>"},
    "boundary_handling": {"score": <float>, "note": "<string>"},
    "loop_convergence":  {"score": <float>, "note": "<string>"},
    "completeness":      {"score": <float>, "note": "<string>"}
  },
  "issues": ["<issue 1>", "<issue 2>", ...],
  "recommendations": ["<rec 1>", "<rec 2>", ...],
  "validation_passed": <true|false>
}
"""


async def validate_prompt(
    prompt_id: str,
    layer: str,
    prompt_text: str,
    gateway_url: str = config.GATEWAY_URL,
    provider: str = config.DEFAULT_PROVIDER,
) -> PopValidationResult:
    """
    Call the LLM Gateway V3 to evaluate a prompt and return a PoP result.

    Args:
        prompt_id:   Identifier string (e.g. "perception_v1").
        layer:       Cognitive layer ("perception", "decision", etc.).
        prompt_text: The full prompt text to evaluate.
        gateway_url: LLM Gateway V3 URL.
        provider:    LLM provider to use for evaluation.

    Returns:
        A validated PopValidationResult instance.
    """
    now = datetime.now(timezone.utc).isoformat()

    user_msg = (
        f"=== PROMPT TO EVALUATE ===\n"
        f"Prompt ID: {prompt_id}\n"
        f"Layer: {layer}\n\n"
        f"--- PROMPT TEXT START ---\n"
        f"{prompt_text}\n"
        f"--- PROMPT TEXT END ---\n\n"
        f"Current timestamp: {now}\n\n"
        f"Please evaluate this prompt and return a PoP validation JSON."
    )

    body = {
        "messages": [{"role": "user", "content": user_msg}],
        "system": _POP_SYSTEM,
        "provider": provider,
        "max_tokens": 1500,
        "temperature": 0.1,
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "prompt_id": {"type": "string"},
                    "layer": {"type": "string"},
                    "validation_timestamp": {"type": "string"},
                    "overall_score": {"type": "number"},
                    "criteria": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "score": {"type": "number"},
                                "note": {"type": "string"}
                            }
                        }
                    },
                    "issues": {"type": "array", "items": {"type": "string"}},
                    "recommendations": {"type": "array", "items": {"type": "string"}},
                    "validation_passed": {"type": "boolean"}
                },
                "required": [
                    "prompt_id", "layer", "validation_timestamp",
                    "overall_score", "criteria", "issues",
                    "recommendations", "validation_passed"
                ]
            },
            "name": "PopValidationResult",
            "strict": True,
        },
    }

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(f"{gateway_url}/v1/chat", json=body)
        resp.raise_for_status()
        data = resp.json()

    raw = data.get("parsed") or _extract_json_from_text(data.get("text", ""))
    if raw is None:
        raise ValueError(f"PoP validator could not parse response: {data.get('text', '')[:300]}")

    # Ensure timestamp
    if not raw.get("validation_timestamp"):
        raw["validation_timestamp"] = now

    # Convert criteria dicts to PopCriterion objects
    criteria_raw = raw.get("criteria", {})
    criteria = {
        k: PopCriterion(score=v.get("score", 0), note=v.get("note", ""))
        for k, v in criteria_raw.items()
    }
    raw["criteria"] = criteria

    return PopValidationResult.model_validate(raw)


def _extract_json_from_text(text: str) -> dict | None:
    """Extract JSON from text, handling code fences."""
    if not text:
        return None
    import re
    # Try raw parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try fenced
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Try bracket extraction
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass
    return None


def print_pop_result(result: PopValidationResult) -> None:
    """Pretty-print a PoP validation result to the terminal."""
    status = "PASSED ✓" if result.validation_passed else "FAILED ✗"
    bar = "═" * 72

    print(f"\n{bar}")
    print(f"  PoP VALIDATION RESULT  |  {result.prompt_id}  |  [{status}]")
    print(bar)
    print(f"  Layer:     {result.layer}")
    print(f"  Timestamp: {result.validation_timestamp}")
    print(f"  Score:     {result.overall_score:.1f} / 10.0")
    print()
    print("  Criteria:")
    for name, criterion in result.criteria.items():
        bar_filled = "█" * int(criterion.score)
        bar_empty  = "░" * (10 - int(criterion.score))
        print(
            f"    {name:<22} {criterion.score:4.1f}  [{bar_filled}{bar_empty}]"
            f"  {criterion.note}"
        )

    if result.issues:
        print("\n  Issues:")
        for issue in result.issues:
            print(f"    ✗ {issue}")

    if result.recommendations:
        print("\n  Recommendations:")
        for rec in result.recommendations:
            print(f"    → {rec}")

    print(f"\n{bar}\n")


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="PoP (Prompt of Prompts) validator for Agent 6 prompts."
    )
    parser.add_argument(
        "layer",
        nargs="?",
        choices=["perception", "decision", "both"],
        default="both",
        help="Which prompt to validate (default: both)",
    )
    parser.add_argument(
        "--dump-json",
        action="store_true",
        help="Print raw JSON instead of formatted output",
    )
    parser.add_argument(
        "--provider",
        default=config.DEFAULT_PROVIDER,
        help=f"LLM provider for evaluation (default: {config.DEFAULT_PROVIDER})",
    )
    args = parser.parse_args()

    setup_logging(
        logs_dir=config.LOGS_DIR,
        log_level="INFO",
        session_id="pop",
        to_file=config.LOG_TO_FILE,
    )

    layers_to_validate = []
    if args.layer in ("perception", "both"):
        layers_to_validate.append(("perception_v1", "perception", PERCEPTION_PROMPT))
    if args.layer in ("decision", "both"):
        layers_to_validate.append(("decision_v1", "decision", DECISION_PROMPT))

    results = []
    for prompt_id, layer, prompt_text in layers_to_validate:
        print(f"\nValidating '{prompt_id}'…")
        try:
            result = await validate_prompt(
                prompt_id=prompt_id,
                layer=layer,
                prompt_text=prompt_text,
                provider=args.provider,
            )
            results.append(result)

            if args.dump_json:
                print(json.dumps(result.model_dump(), indent=2, default=str))
            else:
                print_pop_result(result)

        except Exception as exc:
            print(f"ERROR: PoP validation failed for {prompt_id}: {exc}")
            logger.error(str(exc), extra={"layer": "POP"})
            return 1

    # ── Print hardcoded PoP JSONs (from the embedded comments) ───────────────
    print("\n" + "═" * 72)
    print("  EMBEDDED PoP VALIDATION JSONs (from source comments)")
    print("═" * 72)
    print("\n--- perception_v1 (embedded in perception.py) ---")
    print(json.dumps({
        "prompt_id": "perception_v1",
        "layer": "perception",
        "validation_timestamp": "2026-05-21T00:00:00Z",
        "overall_score": 9.1,
        "criteria": {
            "clarity": {"score": 9.5, "note": "Instructions are precise and unambiguous; role is clearly scoped"},
            "schema_alignment": {"score": 9.5, "note": "All PerceptionOutput fields are explained; constraints documented"},
            "tool_coverage": {"score": 9.5, "note": "All 9 MCP tools listed with signatures and usage notes"},
            "context_utilization": {"score": 9.0, "note": "History, memory, and query all referenced as inputs"},
            "anti_patterns": {"score": 9.0, "note": "No regex, no free-form dicts; JSON schema enforcement stated"},
            "boundary_handling": {"score": 8.5, "note": "Memory-answerable case covered; multi-step ordering explicit"},
            "subgoal_quality": {"score": 9.0, "note": "Atomicity and ordering rules for subgoals are defined"}
        },
        "issues": [
            "No few-shot example included in the prompt",
            "Confidence scoring thresholds not numerically defined"
        ],
        "recommendations": [
            "Add one concrete PerceptionOutput example for a multi_step query",
            "Define: confidence=1.0 means unambiguous classification; 0.5 means ambiguous"
        ],
        "validation_passed": True
    }, indent=2))

    print("\n--- decision_v1 (embedded in decision.py) ---")
    print(json.dumps({
        "prompt_id": "decision_v1",
        "layer": "decision",
        "validation_timestamp": "2026-05-21T00:00:00Z",
        "overall_score": 9.3,
        "criteria": {
            "clarity": {"score": 9.5, "note": "Three action types are precisely defined with their conditions"},
            "schema_alignment": {"score": 9.5, "note": "tool_call/memory_op/final_answer fields fully explained"},
            "loop_convergence": {"score": 9.5, "note": "Explicit no-repeat rule; max_iterations escape hatch"},
            "priority_ordering": {"score": 9.5, "note": "Clear 5-step decision priority prevents ambiguity"},
            "memory_integration": {"score": 9.0, "note": "Both read and write scenarios with correct sequencing"},
            "final_answer_quality": {"score": 9.0, "note": "Explicit completeness and formatting requirements"},
            "error_handling": {"score": 8.5, "note": "Max-iterations escape handles degenerate loops"}
        },
        "issues": [
            "No explicit instruction for handling tool call errors in history",
            "No guidance on conflicting information from multiple tool results"
        ],
        "recommendations": [
            "Add: 'If a tool returned an error, try an alternative approach or skip that subgoal'",
            "Add: 'If tool results conflict, trust the most recent result'"
        ],
        "validation_passed": True
    }, indent=2))

    all_passed = all(r.validation_passed for r in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
