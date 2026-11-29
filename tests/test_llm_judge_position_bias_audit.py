import contextlib
import io
import json
import os
import tempfile
import unittest
from llm_judge_position_bias_audit import (
    JudgeAuditError,
    PairwiseJudgment,
    audit_judge_bias,
    cohens_kappa,
)
from llm_judge_position_bias_audit.cli import main as cli_main


class TestLlmJudgePositionBiasAudit(unittest.TestCase):
    def test_consistent_unbiased_judge(self):
        judgments = [
            PairwiseJudgment("p1", "A", "A", len_a=100, len_b=120),
            PairwiseJudgment("p2", "B", "B", len_a=120, len_b=100),
            PairwiseJudgment("p3", "A", "A", len_a=120, len_b=100),
            PairwiseJudgment("p4", "B", "B", len_a=100, len_b=120),
        ]
        rep = audit_judge_bias(judgments)
        self.assertEqual(rep.swap_consistency_rate, 1.0)
        self.assertEqual(rep.cohens_kappa, 1.0)
        self.assertEqual(rep.position_skew, 0.0)
        self.assertEqual(rep.verdict, "healthy")

    def test_severe_slot1_primacy_bias(self):
        judgments = [
            PairwiseJudgment(f"p{i}", "A", "B", len_a=100, len_b=100)
            for i in range(8)
        ]
        rep = audit_judge_bias(judgments)
        self.assertEqual(rep.swap_consistency_rate, 0.0)
        self.assertEqual(rep.slot1_win_rate, 1.0)
        self.assertEqual(rep.position_skew, 1.0)
        self.assertLess(rep.position_p_value, 0.01)
        self.assertEqual(rep.verdict, "severe_bias")
        self.assertEqual(len(rep.inconsistent_pair_ids), 8)

    def test_length_bias_correlation(self):
        judgments = [
            PairwiseJudgment("p1", "A", "A", len_a=500, len_b=50),
            PairwiseJudgment("p2", "B", "B", len_a=40, len_b=450),
            PairwiseJudgment("p3", "A", "A", len_a=600, len_b=80),
            PairwiseJudgment("p4", "B", "B", len_a=60, len_b=520),
        ]
        rep = audit_judge_bias(judgments)
        self.assertGreater(rep.length_bias_pearson_r, 0.9)
        self.assertEqual(rep.longer_winner_rate, 1.0)

    def test_validation_and_kappa_edge_cases(self):
        with self.assertRaises(JudgeAuditError):
            audit_judge_bias([])
        with self.assertRaises(JudgeAuditError):
            PairwiseJudgment("p1", "C", "A")
        self.assertEqual(cohens_kappa(["A", "A"], ["A", "A"]), 1.0)

    def test_cli_json_input(self):
        rows = [
            {"pair_id": "1", "ab_winner": "A", "ba_winner": "A", "len_a": 10, "len_b": 10},
            {"pair_id": "2", "ab_winner": "tie", "ba_winner": "tie", "len_a": 10, "len_b": 10},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(rows, fh)
            path = fh.name
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--input-json", path])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["total_pairs"], 2)
            self.assertEqual(out["verdict"], "healthy")
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
