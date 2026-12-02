"""Thin adapter to the official offline veckit scorer."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a local Grine1 prediction with veckit")
    parser.add_argument("--setting", required=True, choices=("embryo", "heart"))
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--target", required=True, help="Local pseudo-target file; this is not hidden-test scoring")
    parser.add_argument("--reference", required=True, help="Earlier stage used to measure expression change")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Optional JSON result path")
    args = parser.parse_args()
    try:
        from veckit import score
    except ImportError as exc:
        raise SystemExit("Install the optional scorer with: pip install -e '.[score]'") from exc
    result = score(task="T2", setting=args.setting, input=args.prediction, target=args.target, reference=args.reference, seed=args.seed)
    rendered = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    print(rendered)
    if args.output:
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

