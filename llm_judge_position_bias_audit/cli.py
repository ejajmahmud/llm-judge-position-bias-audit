"""CLI for LLM Judge Position Bias Audit."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import PairwiseJudgment, audit_judge_bias


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit LLM-as-a-Judge AB vs BA swap consistency and bias")
    parser.add_argument("--input-json", default=None, help="Path to JSON list of {pair_id, ab_winner, ba_winner, len_a, len_b}")
    args = parser.parse_args(argv)

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        judgments = [PairwiseJudgment(**row) for row in raw]
    else:
        judgments = [
            PairwiseJudgment("p1", "A", "A", len_a=120, len_b=115),
            PairwiseJudgment("p2", "B", "B", len_a=90, len_b=95),
            PairwiseJudgment("p3", "A", "B", len_a=100, len_b=100),
        ]

    report = audit_judge_bias(judgments)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
