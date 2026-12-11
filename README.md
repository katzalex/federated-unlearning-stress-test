# Stress-Testing FUSED under Realistic Federated Settings

**Mapping the Operating Boundary of Adapter-Based Federated Unlearning (CVPR 2025)**

[![CI](https://github.com/katzalex/federated-unlearning-stress-test/actions/workflows/ci.yml/badge.svg)](https://github.com/katzalex/federated-unlearning-stress-test/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Core Thesis:** *FUSED is a strong, communication-efficient adapter-based federated unlearning method under controlled settings—but under realistic federated stress, its retraining-equivalence is **conditional and mode-dependent**. Our contribution is not to replace FUSED, but to map **where FUSED should be trusted, where it should be qualified, and where exact retraining remains the safer reference**—and why that boundary matters for PEFT-style unlearning as a whole.*

---

## Context & Submission Note

This repository contains the reproducible code, harvested 27-run empirical matrix, forensic Membership Inference Attack (MIA) pipeline, and publication figures from our research extension of **FUSED** (*Unlearning through Knowledge Overwriting: Reversible Federated Unlearning via Selective Sparse Adapter*, Zhong et al., **CVPR 2025**), developed for the graduate course *Privacy-Preserving Data Analysis* (National Central University, Taiwan; Grade: **94/100, A+**).

Rather than replicating FUSED in idealized lab conditions, we treat FUSED as the federated representative of the broader **freeze-and-isolate PEFT unlearning paradigm** and evaluate every stress condition against **paired exact retraining baselines** under a unified evaluation ledger.

---

## Research Questions & Experimental Blueprint

```mermaid
flowchart LR
    B["Upstream FUSED Baseline<br/>(CVPR 2025, Unmodified)"] --> S1["Suite 101: Baseline Anchor<br/>α=1.0, P=1.0 · Class & Client<br/>(RQ0 Fidelity)"]
    B --> S2["Suite 102: FL Stress Matrix<br/>α ∈ {0.5, 0.1} × P ∈ {1.0, 0.5}<br/>(RQ1 Utility & RQ3 Privacy)"]
    B --> S3["Suite 103: Capacity & Lifecycle<br/>Sparsity 5%–20% · 3-Step Chain<br/>(RQ2 Sequential & RQ4 Frontier)"]
    S1 --> H["Forensic Harvester<br/>(True Cohort MIA + Trajectories)"]
    S2 --> H
    S3 --> H
    H --> M["27-Run Research Matrix<br/>& Operating Boundary Map"]
```

| RQ | Core Question | Suite | Paired Reference |
|---|---|---|---|
| **RQ0** | Does our reproduction recover FUSED's promise under ideal conditions ($\alpha=1.0, P=1.0$)? | Suite 101 | Exact Retraining |
| **RQ1** | Do retention (`R-Acc`) and forgetting (`F-Acc`) hold under strong non-IID skew ($\alpha \in \{0.5, 0.1\}$) and client dropouts ($P=0.5$)? | Suite 102 | Exact Retraining |
| **RQ2** | Can a sparse adapter path sustain sequential multi-event deletions (Class 0 → 1 → 2) without catastrophic interference? | Suite 103 | Step-by-step trajectory |
| **RQ3** | Does adapter-based unlearning preserve privacy under stress when audited with cohort-isolated **True MIA**? | Suites 101–102 | Exact Retraining (`0.500`) |
| **RQ4** | Where is the adapter-capacity trade-off frontier across sparsity ratios (`5%`–`20%`)? | Suite 103 | Same base-model sweep |

**Experimental Setup:** CIFAR-10 · ResNet18 (`CNNCifar10`) · 50 federated clients · Dirichlet label partitioning ($\alpha \in \{1.0, 0.5, 0.1\}$) · 25 base FL rounds + 10 FUSED adapter unlearning rounds · 5-shadow-model MIA evaluation.

---

## Key Empirical Findings

### 1. Operating-Region Boundary Map (Summary)

| Operating Zone | Regime | Empirical Verdict | Guidance |
|---|---|---|---|
| **Green Zone** | Mild heterogeneity ($\alpha=1.0$), full participation ($P=1.0$), client unlearning, or short sequential chains | Retention tracks retraining closely (`0.629` vs. `0.634` in class; `0.581` vs. `0.601` in client) at **55–70× lower communication volume** (`24.2 MB` vs. `1,352–1,701 MB`). | **Trustworthy shortcut** when efficiency and reversibility are primary goals. |
| **Yellow Zone** | Moderate non-IID ($\alpha=0.5$), partial dropouts ($P=0.5$), or tight sparsity (`5%–7.5%`) | Shared frozen backbone preserves `R-Acc`, but class forgetting degrades (`F-Acc: 0.094 → 0.167`) and True MIA rises (`0.730–0.842`). | **Qualify claims:** monitor privacy and forgetting separately from utility. |
| **Red Zone** | Severe non-IID + dropout ($\alpha=0.1, P=0.5$) in **class unlearning** or strict privacy compliance | Class `F-Acc` climbs to **`0.300`** (vs. `0.000` for retraining) while True MIA remains **`0.840`**. | **Exact retraining** remains the safer reference. |

---

### 2. Baseline Anchor (RQ0) & Paired Stress Matrix (RQ1 & RQ3)

| Stress Condition ($\alpha, P$) | Forget Mode | FUSED `R-Acc` ↑ | Retrain `R-Acc` ↑ | FUSED `F-Acc` ↓ | Retrain `F-Acc` ↓ | FUSED `C-Acc` ↑ | FUSED `True MIA` ↓ | FUSED vs. Retrain Comm (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $\alpha=1.0,\; P=1.0$ *(Ideal)* | `class` | `0.629` | `0.634` | `0.132` | `0.000` | `0.748` | `0.821` | `24.2` vs. `1352.3` (**55.8×**) |
| $\alpha=1.0,\; P=1.0$ *(Ideal)* | `client` | `0.581` | `0.601` | `0.617` | `0.576` | `0.482` | `0.575` | `24.2` vs. `1701.3` (**70.2×**) |
| $\alpha=0.5,\; P=1.0$ | `class` | `0.574` | `0.607` | `0.094` | `0.000` | `0.740` | `0.815` | `24.2` vs. `2486.6` (**102.6×**) |
| $\alpha=0.5,\; P=1.0$ | `client` | `0.534` | `0.545` | `0.731` | `0.612` | `0.402` | `0.730` | `24.2` vs. `1745.0` (**72.0×**) |
| $\alpha=0.5,\; P=0.5$ | `class` | `0.522` | `0.565` | `0.167` | `0.000` | `0.678` | `0.842` | `24.2` vs. `698.0` (**28.8×**) |
| $\alpha=0.5,\; P=0.5$ | `client` | `0.511` | `0.540` | `0.753` | `0.665` | `0.379` | `0.740` | `24.2` vs. `1265.1` (**52.2×**) |
| $\alpha=0.1,\; P=1.0$ | `class` | `0.480` | `0.476` | `0.151` | `0.000` | `0.665` | `0.735` | `24.2` vs. `1003.4` (**41.4×**) |
| $\alpha=0.1,\; P=1.0$ | `client` | `0.412` | `0.423` | `0.498` | `0.235` | `0.457` | `0.643` | `24.2` vs. `916.1` (**37.8×**) |
| $\alpha=0.1,\; P=0.5$ *(Harsh)* | `class` | `0.397` | `0.414` | **`0.300`** | `0.000` | `0.548` | **`0.840`** | `24.2` vs. `698.0` (**28.8×**) |
| $\alpha=0.1,\; P=0.5$ *(Harsh)* | `client` | `0.401` | `0.396` | `0.316` | `0.146` | `0.543` | `0.653` | `24.2` vs. `567.1` (**23.4×**) |

*Note: Exact retraining anchors `True MIA = 0.500` (random guess) by construction. Context Accuracy is defined as $\text{C-Acc} = \frac{1}{2}(\text{R-Acc} + (1 - \text{F-Acc}))$. Full 27-row dataset (including per-round training/unlearning trajectories) is in [`results/research_matrix.csv`](results/research_matrix.csv).*

#### Baseline Anchor (RQ0)
![Baseline Anchor: FUSED vs Exact Retraining](assets/baseline_anchor.png)

#### RQ1 — Utility Survives Federated Stress Better Than Class Forgetting
The frozen backbone preserves shared representations so `R-Acc` degrades in parallel with retraining, but constraining updates to a sparse adapter path leaves substantial residual knowledge in class forgetting (`F-Acc` up to `0.300` at $\alpha=0.1, P=0.5$ vs. `0.000` for retraining).

![RQ1: Impact of Non-IID Data and Client Dropout](assets/rq1_stress.png)

#### RQ3 — Privacy Must Be Separated From Utility
Utility metrics alone do not validate unlearning quality: even when `R-Acc` is competitive, cohort-isolated **True MIA** exposes elevated residual membership signal (`0.735–0.842` in class mode; `0.575–0.740` in client mode) relative to retraining (`0.500`).

![RQ3: Privacy Vulnerability Heatmap](assets/rq3_privacy.png)

---

### 3. Sequential Lifecycles (RQ2) & Adapter Capacity Frontier (RQ4)

- **RQ2 (Reversibility ≠ Unlimited Reuse):** A 3-step sequential class deletion chain (`Class 0 → Class 1 → Class 2` at $\alpha=1.0, P=1.0$) does **not** collapse catastrophically—instead it exhibits a dip-and-recovery trajectory (`C-Acc: 0.752 → 0.708 → 0.789`, `F-Acc: 0.083 → 0.153 → 0.014`), establishing a conditionally stable lower-bound regime for short chains under benign FL conditions.
- **RQ4 (Capacity Plateau & Privacy Sensitivity):** Sweeping active adapter sparsity from `5%` to `20%` on the identical base model reveals a flat retention plateau (`R-Acc ∈ [0.573, 0.589]`), stronger forgetting above `10%` (`F-Acc: 0.201 → 0.104`), and a pronounced reduction in MIA vulnerability at `20%` (`True MIA: 0.695 → 0.526`).

| Sparsity Ratio | `R-Acc` ↑ | `F-Acc` ↓ | `C-Acc` ↑ | `True MIA` ↓ |
|---:|---:|---:|---:|---:|
| `5.0%` | `0.589` | `0.201` | `0.694` | `0.695` |
| `7.5%` | `0.579` | `0.160` | `0.710` | `0.673` |
| `10.0%` *(Step 1)* | `0.586` | `0.083` | `0.752` | `0.714` |
| `12.5%` | `0.573` | `0.104` | `0.735` | `0.600` |
| `20.0%` | `0.584` | `0.104` | `0.740` | **`0.526`** |

| RQ2: Sequential Unlearning Stability | RQ4: Adapter Capacity Frontier |
|---|---|
| ![RQ2 Sequential Stability](assets/rq2_sequential.png) | ![RQ4 Adapter Capacity Frontier](assets/rq4_capacity.png) |

---

## Fairness & Limitations (*What We Did Not Claim*)

Strong empirical audits are explicit about their boundaries:
- **Single primary backbone & dataset:** Stress suites focus on CIFAR-10 / ResNet18 (`CNNCifar10`) across 50 clients; multi-domain cross-silo generalization remains future work.
- **Benign sequential regime:** RQ2 evaluates 3 sequential deletions under $\alpha=1.0, P=1.0$; longer deletion chains under severe non-IID skew represent the next frontier.
- **Empirical MIA vs. formal guarantees:** True MIA scores provide systematic adversarial evidence rather than formal $(\varepsilon, \delta)$-differential privacy proofs.
- **Sparsity lower bound:** Capacity sweeps cover `5%–20%`; extreme ultra-sparse collapse regimes (`<5%`) were not pushed in this study.

---

## Quickstart

### 1. Install
```bash
# Lightweight install (reproduce figures, harvesting & unit tests — no GPU required)
pip install -e ".[dev]"

# Full install (adds PyTorch, torchvision, PEFT, timm for running FL training suites)
pip install -e ".[train,dev]"
```

### 2. Reproduce All Publication Figures (Instant)
```bash
python scripts/generate_figures.py --matrix results/research_matrix.csv --out-dir assets
# Add --transparent to also export slide-ready transparent PNGs
```

### 3. Inspect or Run Experiment Suites (Declarative YAML)
```bash
# Preview the full 25-node experimental plan across Suites 101–103 without launching training
python scripts/run_suite.py --suite all --dry-run

# Run a single suite (e.g., Suite 101 Baseline Anchor) or specific nodes
python scripts/run_suite.py --suite 101
python scripts/run_suite.py --suite 102 --nodes 9 10 13 14

# Harvest trace logs & ledger into the research matrix CSV
python scripts/harvest_matrix.py --ledger results/experiments_ledger.jsonl --output results/research_matrix.csv
```

### 4. Run Automated Tests
```bash
pytest
```

---

## Repository Structure

```text
.
├── configs/
│   └── suites.yaml               # Declarative definitions for Suites 101–103
├── src/fused_stress/             # Modular stress-testing & analysis package
│   ├── baseline_bridge.py        # Runtime guards isolating unmodified upstream baseline/
│   ├── data.py                   # Non-IID DataLoader utilities & retrain/relabel builders
│   ├── metrics.py                # R-Acc / F-Acc / C-Acc, sparsity audit, comm estimator
│   ├── privacy.py                # Standardized MIA evaluation & stdout/CSV extractor
│   ├── runner.py                 # Unified suite orchestrator with --dry-run & Tee logging
│   ├── harvest.py                # Multi-line forensic trace-log harvester
│   └── plotting.py               # Publication-grade RQ0–RQ4 & per-run figure generators
├── scripts/                      # Thin CLI entrypoints (run_suite, harvest_matrix, generate_figures, smoke_test)
├── results/
│   ├── research_matrix.csv       # Canonical 27-run empirical matrix with trajectories
│   └── experiments_ledger.jsonl  # Structured experiment run ledger
├── assets/                       # Publication figures (RQ0–RQ4) embedded above
├── tests/                        # Fast pytest suite covering metrics, harvesting, plotting & CLI
├── baseline/                     # Unmodified upstream FUSED (CVPR 2025) implementation
└── pyproject.toml                # PEP 621 packaging & console scripts
```

---

## Upstream Attribution & Citation

The `baseline/` directory preserves the official reference implementation of **FUSED** from [Zhong-Zhengyi/FUSED-Code](https://github.com/Zhong-Zhengyi/FUSED-Code) without modifying its source files. Our runtime protection guards (`protected_init_network`, `protected_erase_forget_class`) are injected cleanly in memory via [`src/fused_stress/baseline_bridge.py`](src/fused_stress/baseline_bridge.py).

If you reference the original FUSED method, please cite:
```bibtex
@inproceedings{zhong2025fused,
  title     = {Unlearning through Knowledge Overwriting: Reversible Federated Unlearning via Selective Sparse Adapter},
  author    = {Zhong, Zhengyi and Bao, Weidong and Wang, Ji and Zhang, Shuai and Zhou, Jingxuan and Lyu, Lingjuan and Lim, Wei Yang Bryan},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```
