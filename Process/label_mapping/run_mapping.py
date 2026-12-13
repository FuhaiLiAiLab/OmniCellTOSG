#!/usr/bin/env python3
"""Normalize metadata: run --mode auto, run --mode review, or resume."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from label_mapping.pipeline import run, resume
    from label_mapping.templates import create_local_settings
else:
    from .pipeline import run, resume
    from .templates import create_local_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--dataset-dir", type=Path, help="Override the dataset directory for local/server runs")
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run", help="Prepare mappings and optionally publish automatically")
    execute.add_argument("--mode", choices=("auto", "review"), default="auto")
    execute.add_argument("--no-llm", action="store_true", help="Use deterministic rules and manual review only")
    execute.add_argument("--retry-unresolved", action="store_true", help="Re-evaluate unresolved cached decisions")
    complete = commands.add_parser("resume", help="Validate human selections and publish; blank entries stay null")
    complete.add_argument("--review", type=Path, help="Optional pending_review.json from a specific run")
    initialize = commands.add_parser("init-config", help="Create ignored local configuration and empty private rules")
    initialize.add_argument("--directory", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.command == "run":
        run(args.config, args.mode, args.no_llm, args.retry_unresolved, dataset_dir=args.dataset_dir)
    elif args.command == "resume":
        resume(args.config, args.review, dataset_dir=args.dataset_dir)
    else:
        create_local_settings(args.directory)


if __name__ == "__main__":
    main()
