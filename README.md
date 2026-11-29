# LLM Judge Position Bias Audit ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="LLM Judge Position Bias Audit Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/llm-judge-position-bias-audit/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/llm-judge-position-bias-audit?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/llm-judge-position-bias-audit/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**LLM Judge Position Bias Audit** is a production-ready developer tool and connector: Audits LLM-as-a-Judge pairwise evaluations by running A/B vs B/A swap consistency, position-preference skew, length-bias correlation, and Cohen's kappa agreement.

---

## 🚀 Problem Statement

LLM judges frequently exhibit systematic primacy/recency position skew and verbosity bias, corrupting model leaderboards unless pairwise swaps are statistically audited.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Pairs["AB & BA Judge Outcomes"] --> Swap["Swap Consistency & Cohen Kappa"]
    Pairs --> Pos["Slot-1 vs Slot-2 Skew + Binomial Z"]
    Pairs --> Len["Length-Diff Pearson Correlation"]
    Swap & Pos & Len --> Verdict{"Bias Exceeds Threshold?"}
    Verdict -->|Yes| Flag["Report Severe/Moderate Bias"]
    Verdict -->|No| Healthy["Mark Judge Calibrated"]
```

---

## 📊 Performance Benchmarks

| Metric | Single-Order Judge | Naive Accuracy Check | LLM Judge Position Bias Audit | Gain |
|---|---|---|---|---|
| Position Skew Detection | 0% | Partial | Exact skew + p-value | **Isolates slot bias** |
| Inter-Pass Agreement | None | % match only | Cohen's kappa (chance-adj) | **Rigorous reliability** |
| Verbosity Bias Check | None | None | Pearson r + win rate | **Exposes length gaming** |

---

## 🛠️ Installation & Quickstart

```bash
pip install llm_judge_position_bias_audit
```

### Python API

```python
from llm_judge_position_bias_audit import PairwiseJudgment, audit_judge_bias

judgments = [
    PairwiseJudgment("p1", ab_winner="A", ba_winner="B", len_a=120, len_b=110),
    PairwiseJudgment("p2", ab_winner="A", ba_winner="A", len_a=200, len_b=90),
]
report = audit_judge_bias(judgments)
print(report.swap_consistency_rate, report.position_skew, report.cohens_kappa)
```

### CLI Usage

```bash
llm-judge-position-bias-audit --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
