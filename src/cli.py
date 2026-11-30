"""CLI entrypoint (`funnel-debug`) for Funnel-GPT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from src.model import GPTModel
from src.report import write_html_report
from src.score import score_non_converting_sessions
from src.tokenizer import EventTokenizer, load_sessions_from_csv
from src.train import select_device, split_sessions_by_goal, train_funnel_gpt


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("csv_path", help="Path to 3-column CSV (session_id, timestamp, event_name)")
    parser.add_argument("--goal", required=True, help="Goal event name defining a converting session (e.g. purchase)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory for model.pt, tokenizer.json, metrics.json")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size (default: 64)")
    parser.add_argument("--model-size", choices=["mini", "medium"], default="mini", help="Model preset: mini (~812k params) or medium (~4.8M params)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="funnel-debug",
        description="Debug product conversion funnels with a from-scratch PyTorch GPT model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. End-to-end train + score + report
    run_parser = subparsers.add_parser(
        "run",
        help="Train on converting sessions, score abandoned sessions, and generate report.html",
    )
    _add_train_args(run_parser)
    run_parser.add_argument("--out", default="report.html", help="Output standalone HTML report path (default: report.html)")
    run_parser.add_argument(
        "--include-entry",
        action="store_true",
        help="Include Click #0 ([START] -> landing page) when searching for breakpoints (default: skip Click #0 to focus on mid-funnel breaks)",
    )

    # 2. Train-only subcommand
    train_parser = subparsers.add_parser(
        "train",
        help="Train Funnel-GPT on converting sessions and save model.pt + tokenizer.json + metrics.json",
    )
    _add_train_args(train_parser)

    # 3. Score-only subcommand (reuse saved checkpoint without retraining)
    score_parser = subparsers.add_parser(
        "score",
        help="Score a new CSV against a previously saved model.pt without retraining",
    )
    score_parser.add_argument("csv_path", help="Path to 3-column CSV (session_id, timestamp, event_name)")
    score_parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing saved model.pt, tokenizer.json, metrics.json")
    score_parser.add_argument("--goal", default=None, help="Goal event name (defaults to goal saved in model.pt)")
    score_parser.add_argument("--out", default="report.html", help="Output standalone HTML report path (default: report.html)")
    score_parser.add_argument(
        "--include-entry",
        action="store_true",
        help="Include Click #0 ([START] -> landing page) when searching for breakpoints",
    )

    return parser


def _print_top_transitions(score_result: dict) -> None:
    top = score_result["top_transitions"]
    if not top:
        print("\nTop Unusual Mid-Funnel Transitions: 0 sessions exceeded the session-level P95 threshold.")
        return
    print(f"\nTop {len(top)} Unusual Mid-Funnel Transitions (Worth Investigating):")
    for rank, cluster in enumerate(top, start=1):
        print(
            f"  {rank}. {cluster.transition_label}  "
            f"({cluster.count:,} sessions | {cluster.pct_flagged:.1f}% of flagged | "
            f"{cluster.pct_dropoffs:.2f}% of all drop-offs | mean surprisal {cluster.mean_surprisal:.3f})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("run", "train"):
        t0 = time.perf_counter()
        print(
            f"[funnel-debug] Training ({args.model_size}) on converting sessions "
            f"(goal='{args.goal}', epochs={args.epochs})...",
            flush=True,
        )
        train_result = train_funnel_gpt(
            csv_path=args.csv_path,
            goal_event=args.goal,
            epochs=args.epochs,
            batch_size=args.batch_size,
            artifacts_dir=args.artifacts_dir,
            seed=args.seed,
            model_size=args.model_size,
            verbose=True,
        )

        metrics = train_result["metrics"]
        print(
            f"[funnel-debug] Trained on {metrics['converting_sessions']:,} converting sessions "
            f"(device={metrics['device']}, size={metrics['model_size']}, params={metrics['param_count']:,}, "
            f"train_loss={metrics['final_train_loss']:.4f}, best_val_loss={metrics['final_val_loss']:.4f}, "
            f"p95={metrics['p95_threshold']:.4f})",
            flush=True,
        )

        if args.command == "train":
            elapsed = time.perf_counter() - t0
            print(f"[funnel-debug] Saved artifacts to {train_result['artifacts_dir']} in {elapsed:.1f}s.")
            return 0

        print(f"[funnel-debug] Scoring {metrics['non_converting_sessions']:,} non-converting sessions...", flush=True)
        score_result = score_non_converting_sessions(
            model=train_result["model"],
            tokenizer=train_result["tokenizer"],
            non_converting_sessions=train_result["non_converting_sessions"],
            p95_threshold=train_result["p95_threshold"],
            device=train_result["device"],
            top_k=5,
            sample_traces_count=10,
            skip_entry=not args.include_entry,
        )

        anomalous_count = score_result["anomalous_sessions_count"]
        print(
            f"[funnel-debug] Flagged {anomalous_count:,} / {metrics['non_converting_sessions']:,} "
            f"abandoned sessions exceeding P95 surprisal ({metrics['p95_threshold']:.4f}).",
            flush=True,
        )

        report_path = write_html_report(
            out_path=args.out,
            metrics=metrics,
            top_transitions=score_result["top_transitions"],
            sample_traces=score_result["sample_traces"],
            source_csv=Path(args.csv_path),
        )

        elapsed = time.perf_counter() - t0
        _print_top_transitions(score_result)
        print(f"\n[funnel-debug] Saved artifacts to {train_result['artifacts_dir']} and report to {report_path} in {elapsed:.1f}s.")
        return 0

    if args.command == "score":
        t0 = time.perf_counter()
        art_dir = Path(args.artifacts_dir)
        device = select_device()
        ckpt = torch.load(art_dir / "model.pt", map_location="cpu", weights_only=False)
        tokenizer = EventTokenizer.load(art_dir / "tokenizer.json")
        model = GPTModel(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        goal_event = args.goal or ckpt["goal_event"]
        p95_threshold = float(ckpt["p95_threshold"])

        all_sessions = load_sessions_from_csv(args.csv_path)
        converting, non_converting = split_sessions_by_goal(all_sessions, goal_event)

        # Load saved training metrics for report header, updating session counts for the scored CSV
        metrics_path = art_dir / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            metrics = {
                "param_count": model.count_parameters(),
                "vocab_size": tokenizer.vocab_size,
                "epochs": 0,
                "final_train_loss": 0.0,
                "final_val_loss": 0.0,
            }
        total_sessions = len(all_sessions)
        conv_rate = (100.0 * len(converting) / total_sessions) if total_sessions > 0 else 0.0
        metrics.update(
            {
                "goal_event": goal_event,
                "device": str(device),
                "total_sessions": total_sessions,
                "converting_sessions": len(converting),
                "non_converting_sessions": len(non_converting),
                "conversion_rate_pct": round(conv_rate, 2),
                "p95_threshold": round(p95_threshold, 5),
            }
        )

        print(
            f"[funnel-debug] Loaded {art_dir / 'model.pt'} ({model.count_parameters():,} params, "
            f"device={device}, p95={p95_threshold:.4f}). Scoring {len(non_converting):,} abandoned sessions...",
            flush=True,
        )
        score_result = score_non_converting_sessions(
            model=model,
            tokenizer=tokenizer,
            non_converting_sessions=non_converting,
            p95_threshold=p95_threshold,
            device=device,
            top_k=5,
            sample_traces_count=10,
            skip_entry=not args.include_entry,
        )

        anomalous_count = score_result["anomalous_sessions_count"]
        print(
            f"[funnel-debug] Flagged {anomalous_count:,} / {len(non_converting):,} "
            f"abandoned sessions exceeding P95 surprisal ({p95_threshold:.4f}).",
            flush=True,
        )

        report_path = write_html_report(
            out_path=args.out,
            metrics=metrics,
            top_transitions=score_result["top_transitions"],
            sample_traces=score_result["sample_traces"],
            source_csv=Path(args.csv_path),
        )
        elapsed = time.perf_counter() - t0
        _print_top_transitions(score_result)
        print(f"\n[funnel-debug] Scored and saved report to {report_path} in {elapsed:.1f}s.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
