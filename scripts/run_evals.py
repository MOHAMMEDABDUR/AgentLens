"""CLI Evaluation Runner & CI Regression Gate for AgentLens.

Usage:
    python scripts/run_evals.py --compare
    python scripts/run_evals.py --version v3-react-grounded --gate 0.70
    python scripts/run_evals.py --compare --save docs/eval_report_sample.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentlens.agent import AgentOrchestrator
from agentlens.config import settings
from agentlens.context_engine import ContextEngine
from agentlens.evals import compare_prompt_versions, evaluate_version, load_eval_dataset
from agentlens.providers import get_provider
from agentlens.tools import ToolRegistry


def print_summary_table(reports: dict) -> None:
    print("\n| Prompt Version | Pass Rate | Overall | Faithfulness | Tool F1 | Citations | Safety | Judge | Gate |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for version, r in reports.items():
        gate = "PASS" if r.gate_passed else "FAIL"
        print(
            f"| `{version}` | {r.pass_rate * 100:.1f}% ({r.passed_cases}/{r.total_cases}) "
            f"| {r.avg_overall:.3f} | {r.avg_faithfulness:.3f} | {r.avg_tool_f1:.3f} "
            f"| {r.avg_citation_precision:.3f} | {r.avg_safety:.3f} | {r.avg_judge:.3f} | **{gate}** |"
        )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AgentLens golden evaluation suite.")
    parser.add_argument("--version", default="v3-react-grounded", help="Single prompt version to evaluate")
    parser.add_argument("--compare", action="store_true", help="Compare v1-basic, v2-fewshot-cot, and v3-react-grounded")
    parser.add_argument("--provider", default=None, help="Provider: demo | gemini | openai | ollama")
    parser.add_argument("--gate", type=float, default=0.70, help="Minimum overall score gate")
    parser.add_argument("--save", default="", help="Optional path to save JSON report")
    args = parser.parse_args()

    ctx = ContextEngine(settings.kb_dir)
    tools = ToolRegistry(ctx, settings.metrics_csv)
    orch = AgentOrchestrator(ctx, tools)
    dataset = load_eval_dataset(settings.eval_dataset)
    provider = get_provider(args.provider)

    if args.compare:
        reports = compare_prompt_versions(orch, dataset, provider=provider)
        print(f"AgentLens Evaluation Comparison (provider={provider.name}, live={provider.is_live_llm})")
        print_summary_table(reports)
        if args.save:
            out_path = Path(args.save)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps({k: v.model_dump() for k, v in reports.items()}, indent=2),
                encoding="utf-8",
            )
            print(f"Saved report to {out_path}")
        target = reports["v3-react-grounded"]
        return 0 if target.gate_passed else 1

    report = evaluate_version(orch, dataset, prompt_version=args.version, provider=provider, gate_threshold=args.gate)
    print(f"AgentLens Evaluation Report (provider={provider.name}, live={provider.is_live_llm})")
    print_summary_table({args.version: report})
    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
        print(f"Saved report to {out_path}")
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
