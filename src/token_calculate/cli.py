from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from token_calculate.api import create_app
from token_calculate.config import AppConfig
from token_calculate.models import DryRunRequest, DryRunResult, ProviderName, SessionSummary
from token_calculate.pricing import PricingCatalog
from token_calculate.proxy_service import ProxyService
from token_calculate.storage import SQLiteStorage


def format_dry_run_report(result: DryRunResult) -> str:
    b = result.compressed_breakdown
    f = result.forecast
    lines = [
        f"=== DRY-RUN FLIGHT REPORT [{result.provider.value}/{result.model_id}] ===",
        f"Session: {result.session_id} | Compression: {result.compression_mode.value} "
        f"(saved {result.saved_tokens} tok / ${result.saved_usd:.6f})",
        f"Input Breakdown ({b.total_tokens:,} tokens):",
        f"  - System Prompt : {b.system_prompt:>6,} ({b.system_prompt_pct:>5.1f}%)",
        f"  - History       : {b.conversation_history:>6,} ({b.conversation_history_pct:>5.1f}%)",
        f"  - Tool Schemas  : {b.tool_schemas:>6,} ({b.tool_schemas_pct:>5.1f}%)",
        f"  - Attached Files: {b.attached_files:>6,} ({b.attached_files_pct:>5.1f}%)",
        f"  - Other         : {b.other:>6,} ({b.other_pct:>5.1f}%)",
        f"Context Window: {result.context_utilization_pct:.2f}% "
        f"[{result.context_alert_level.value.upper()}] "
        f"| Remaining: {result.remaining_context_tokens:,} tok",
        f"Forecast Corridor ({'cold-start' if f.is_cold_start else f'{f.sample_size} steps'}):",
        f"  - Reasoning: {f.min_reasoning_tokens:,} .. {f.expected_reasoning_tokens:,} "
        f".. {f.high_reasoning_tokens:,} tok",
        f"  - Output   : {f.min_output_tokens:,} .. {f.expected_output_tokens:,} "
        f".. {f.high_output_tokens:,} tok",
        f"  - Est Cost : ${f.min_total_cost_usd:.6f} .. ${f.expected_total_cost_usd:.6f} "
        f".. ${f.high_total_cost_usd:.6f}",
        "What-If Matrix:",
    ]
    for item in result.what_if:
        fit = "FITS" if item.fits_context else "OVERFLOW"
        lines.append(
            f"  * {item.model_id:<20} | {item.projected_total_tokens:>7,} / "
            f"{item.context_window:>9,} "
            f"({item.context_utilization_pct:>5.1f}%) | {fit:<8} | ${item.estimated_cost_usd:.6f}"
        )
    if result.budget_warning:
        lines.append(f"ALERT: {result.budget_warning}")
    return "\n".join(lines)


def format_session_status_report(summary: SessionSummary) -> str:
    rem_req = (
        f"~{summary.estimated_remaining_requests}"
        if summary.estimated_remaining_requests is not None
        else "N/A"
    )
    lines = [
        f"=== FLIGHT COMPUTER STATUS [{summary.session_id}] ===",
        f"Steps: {summary.total_steps} | Mode: {summary.settings.compression_mode.value} | "
        f"CB Policy: {summary.settings.circuit_breaker_action.value} | "
        f"Privacy: {'ON' if summary.settings.privacy_mode else 'OFF'}",
        f"Tokens: In={summary.total_input_tokens:,} | Think={summary.total_reasoning_tokens:,} | "
        f"Out={summary.total_output_tokens:,} | Total={summary.total_tokens:,}",
        f"Saved : {summary.total_saved_tokens:,} tokens (${summary.total_saved_usd:.6f})",
        f"Budget: Spent ${summary.total_cost_usd:.6f} / "
        f"Limit ${summary.settings.budget_limit_usd:.4f} | "
        f"Remaining ${summary.remaining_budget_usd:.6f} ({rem_req} remaining requests)",
        f"Health: Context {summary.latest_context_utilization_pct:.2f}% "
        f"[{summary.latest_context_alert_level.value.upper()}] | "
        f"Water Ratio {summary.avg_thinking_to_output_ratio:.2f}x | "
        f"CB Triggers: {summary.circuit_breaker_triggers}",
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="token-calculate",
        description="Local flight computer and financial control proxy for LLM agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser(
        "serve",
        help="Start the localhost proxy server and web dashboard.",
    )
    serve_p.add_argument("--host", default="127.0.0.1", help="Localhost bind address.")
    serve_p.add_argument("--port", type=int, default=8787, help="Localhost TCP port.")

    dry_p = subparsers.add_parser(
        "dry-run",
        help="Simulate token breakdown, forecast corridor, and What-If model comparison.",
    )
    dry_p.add_argument("--file", required=True, help="Path to JSON request payload file.")
    dry_p.add_argument(
        "--provider",
        default="openai",
        choices=["openai", "anthropic", "gemini"],
        help="Target LLM API provider format.",
    )
    dry_p.add_argument("--model", default="o3-mini", help="Target model identifier.")
    dry_p.add_argument("--session", default="default", help="Session ID for history tracking.")

    status_p = subparsers.add_parser(
        "status",
        help="Print compact flight-computer summary for a session.",
    )
    status_p.add_argument("--session", default="default", help="Session ID to inspect.")

    receipt_p = subparsers.add_parser(
        "receipt",
        help="Export a session receipt in JSON or Markdown.",
    )
    receipt_p.add_argument("--session", default="default", help="Session ID to export.")
    receipt_p.add_argument(
        "--format",
        default="markdown",
        choices=["json", "markdown"],
        help="Output receipt format.",
    )
    receipt_p.add_argument("--out", default=None, help="Optional file path to save receipt.")

    subparsers.add_parser("models", help="List configured models and local pricing catalog.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = AppConfig.from_env()

    if args.command == "serve":
        serve_config = config.model_copy(update={"host": args.host, "port": args.port})
        app = create_app(config=serve_config)
        uvicorn.run(app, host=serve_config.host, port=serve_config.port, log_level="info")
        return 0

    storage = SQLiteStorage(config.db_path, config)
    pricing = PricingCatalog.from_file(config.pricing_catalog_path)

    if args.command == "models":
        for model in pricing.list_models():
            print(
                f"{model.model_id:<22} | {model.provider.value:<9} | "
                f"ctx={model.context_window:>8,} | in=${model.input_cost_per_million:.2f}/M | "
                f"out=${model.output_cost_per_million:.2f}/M"
            )
        return 0

    if args.command == "status":
        summary = storage.get_session_summary(args.session)
        print(format_session_status_report(summary))
        return 0

    service = ProxyService(config=config, storage=storage, pricing=pricing)

    async def _run_async() -> int:
        try:
            if args.command == "dry-run":
                payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
                req = DryRunRequest(
                    session_id=args.session,
                    provider=ProviderName(args.provider),
                    model_id=args.model,
                    payload=payload,
                )
                result = await service.dry_run(req)
                print(format_dry_run_report(result))
                return 0

            if args.command == "receipt":
                content, _mime = await service.export_receipt(args.session, args.format)
                if args.out:
                    Path(args.out).write_text(content, encoding="utf-8")
                    print(f"Saved receipt to {args.out}")
                else:
                    sys.stdout.write(content)
                return 0
        finally:
            await service.close()
        return 0

    return asyncio.run(_run_async())


if __name__ == "__main__":
    raise SystemExit(main())
