"""Statistical audit of LLM-as-a-Judge pairwise swap consistency, position skew, and length bias."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence


class JudgeAuditError(ValueError):
    """Raised when pairwise judgment inputs are invalid or empty."""


_VALID_CHOICES = ("A", "B", "tie")


@dataclass(frozen=True)
class PairwiseJudgment:
    """One evaluated pair presented in both (A, B) and (B, A) order.

    ab_winner and ba_winner identify the winning candidate ('A', 'B', or 'tie'):
    - In AB order (slot1=A, slot2=B), 'A' is slot1 and 'B' is slot2.
    - In BA order (slot1=B, slot2=A), 'B' is slot1 and 'A' is slot2.
    """

    pair_id: str
    ab_winner: str
    ba_winner: str
    len_a: int = 0
    len_b: int = 0

    def __post_init__(self) -> None:
        if not self.pair_id:
            raise JudgeAuditError("pair_id must be non-empty")
        if self.ab_winner not in _VALID_CHOICES or self.ba_winner not in _VALID_CHOICES:
            raise JudgeAuditError(f"Winners must be one of {_VALID_CHOICES}")
        if self.len_a < 0 or self.len_b < 0:
            raise JudgeAuditError("Candidate lengths must be non-negative")


@dataclass
class JudgeBiasReport:
    total_pairs: int
    swap_consistency_rate: float
    cohens_kappa: float
    slot1_win_rate: float
    slot2_win_rate: float
    tie_rate: float
    position_skew: float
    position_p_value: float
    length_bias_pearson_r: float
    longer_winner_rate: float
    verdict: str
    inconsistent_pair_ids: List[str] = field(default_factory=list)


def cohens_kappa(rater1: Sequence[str], rater2: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa agreement between two label sequences."""
    if len(rater1) != len(rater2) or not rater1:
        raise JudgeAuditError("Rater sequences must be non-empty and equal length")
    n = len(rater1)
    labels = sorted(set(rater1) | set(rater2))
    observed = sum(1 for a, b in zip(rater1, rater2) if a == b) / n
    counts1: Dict[str, int] = {lbl: 0 for lbl in labels}
    counts2: Dict[str, int] = {lbl: 0 for lbl in labels}
    for a, b in zip(rater1, rater2):
        counts1[a] += 1
        counts2[b] += 1
    expected = sum((counts1[lbl] / n) * (counts2[lbl] / n) for lbl in labels)
    if expected >= 1.0 - 1e-12:
        return 1.0 if observed >= 1.0 - 1e-12 else 0.0
    return round((observed - expected) / (1.0 - expected), 6)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return round(num / (den_x * den_y), 6)


def _two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for p0=0.5 using normal/exact calculation."""
    if n == 0:
        return 1.0
    if n <= 60:
        obs_prob = math.comb(n, k) * (0.5 ** n)
        p_val = sum(
            math.comb(n, i) * (0.5 ** n)
            for i in range(n + 1)
            if math.comb(n, i) * (0.5 ** n) <= obs_prob + 1e-15
        )
        return round(min(1.0, p_val), 6)
    z = abs(k - 0.5 * n) / math.sqrt(0.25 * n)
    return round(min(1.0, math.erfc(z / math.sqrt(2.0))), 6)


def audit_judge_bias(judgments: Sequence[PairwiseJudgment]) -> JudgeBiasReport:
    """Audit pairwise AB vs BA judge outputs for position bias, agreement, and length bias."""
    if not judgments:
        raise JudgeAuditError("At least one PairwiseJudgment is required")

    n = len(judgments)
    inconsistent_ids = [j.pair_id for j in judgments if j.ab_winner != j.ba_winner]
    swap_consistency_rate = round((n - len(inconsistent_ids)) / n, 6)

    kappa = cohens_kappa(
        [j.ab_winner for j in judgments],
        [j.ba_winner for j in judgments],
    )

    slot1_wins = 0
    slot2_wins = 0
    ties = 0
    for j in judgments:
        # AB pass: slot1=A, slot2=B
        if j.ab_winner == "A":
            slot1_wins += 1
        elif j.ab_winner == "B":
            slot2_wins += 1
        else:
            ties += 1
        # BA pass: slot1=B, slot2=A
        if j.ba_winner == "B":
            slot1_wins += 1
        elif j.ba_winner == "A":
            slot2_wins += 1
        else:
            ties += 1

    total_votes = 2 * n
    slot1_win_rate = round(slot1_wins / total_votes, 6)
    slot2_win_rate = round(slot2_wins / total_votes, 6)
    tie_rate = round(ties / total_votes, 6)

    non_tie = slot1_wins + slot2_wins
    if non_tie == 0:
        position_skew = 0.0
        position_p_value = 1.0
    else:
        position_skew = round((slot1_wins - slot2_wins) / non_tie, 6)
        position_p_value = _two_sided_binomial_p(slot1_wins, non_tie)

    # Length bias across each judgment pass
    len_diffs: List[float] = []
    outcomes: List[float] = []
    longer_wins = 0
    unequal_len_non_tie = 0
    for j in judgments:
        diff = float(j.len_a - j.len_b)
        for w in (j.ab_winner, j.ba_winner):
            len_diffs.append(diff)
            outcomes.append(1.0 if w == "A" else (-1.0 if w == "B" else 0.0))
            if j.len_a != j.len_b and w in ("A", "B"):
                unequal_len_non_tie += 1
                if (w == "A" and j.len_a > j.len_b) or (w == "B" and j.len_b > j.len_a):
                    longer_wins += 1

    length_r = _pearson_r(len_diffs, outcomes)
    longer_winner_rate = round(longer_wins / unequal_len_non_tie, 6) if unequal_len_non_tie else 0.5

    if abs(position_skew) >= 0.35 or swap_consistency_rate < 0.65:
        verdict = "severe_bias"
    elif abs(position_skew) >= 0.15 or swap_consistency_rate < 0.85 or abs(length_r) >= 0.45:
        verdict = "moderate_bias"
    else:
        verdict = "healthy"

    return JudgeBiasReport(
        total_pairs=n,
        swap_consistency_rate=swap_consistency_rate,
        cohens_kappa=kappa,
        slot1_win_rate=slot1_win_rate,
        slot2_win_rate=slot2_win_rate,
        tie_rate=tie_rate,
        position_skew=position_skew,
        position_p_value=position_p_value,
        length_bias_pearson_r=length_r,
        longer_winner_rate=longer_winner_rate,
        verdict=verdict,
        inconsistent_pair_ids=inconsistent_ids,
    )
