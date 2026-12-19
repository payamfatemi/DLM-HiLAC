# DLM-HiLAC Research Implementation

**Authors:** Seyed Payam Fatemi and Nahideh Derakhshanfard.

**Release status:** Candidate research artifact; exact reproduction of the manuscript results has not been verified. See [release audit](docs/RELEASE_AUDIT.md). The internal Python package remains `hilac_dlm` (version 0.1.0). [Persian documentation](README_FA.md).

**Dataset:** Obtain the Shanghai Telecom trace directly from its [provider](https://wangshangguang.github.io/telecom_dataset/). Do not redistribute raw or restricted derived data. No trace, trained checkpoint, or original experiment outputs are bundled.

**Citation:** See [CITATION.cff](CITATION.cff). No DOI has yet been assigned. Publication and license require author approval.

This repository provides a modular, executable research implementation of **DLM-HiLAC** for adaptive data lifecycle management in **IoT–Edge–Cloud** environments.

The codebase is structured around the methodology described in Chapters 3 and 4 of the thesis and includes the main components of the proposed framework:

- Proximal Policy Optimization (**PPO**)
- **Actor–Critic** architecture
- **GRU** temporal encoder
- Hierarchical and conditional action space
- Invalid-action **masking**
- Adaptive **Top-K** micro-batch selection
- **Lyapunov virtual queues** for long-term constraints
- **Generalized Advantage Estimation (GAE)**
- Online reconfiguration using **Trigger / Gain / Hysteresis / Dwell-time** logic

> **Research note:** The LYADRL and BRPS implementations included in this repository are research-oriented reimplementations adapted to the common simulator used by this project. They are not claimed to be the official code released by the original authors. Exact reproduction of published baseline results would require the authors' official implementations or complete access to all original experimental details and hyperparameters.

---

## 1. Main Features

The project currently provides:

- Three-layer **IoT–Edge–Cloud simulator**
- Trace-driven simulation support
- Shanghai Telecom trace loading and preprocessing
- Synthetic workload mode for running the entire project without the real dataset
- IoT stream **micro-batching**
- Data age and freshness calculation
- Base utility and context-aware utility calculation
- Data–node compatibility scoring
- Adaptive **Top-K** selection with waiting debt to reduce starvation
- Hierarchical lifecycle actions covering:
  - Retain
  - Process
  - Transfer
  - Archive
  - Discard
  - Destination selection
  - Data reduction level
  - Retention class
  - Replica count
- Hard constraint enforcement before action sampling
- Long-term constraint control using Lyapunov virtual queues
- PPO training with GAE and a rollout buffer
- GRU-based temporal state representation
- Trigger / Gain / Hysteresis / Dwell-time migration and replication control
- Evaluation using the three primary thesis metrics:
  - Data Freshness
  - End-to-End Delay
  - Energy Consumption
- Experiment scenarios for:
  - Data arrival rate
  - Edge storage capacity
  - Network bandwidth
  - Network latency
- Checkpoint saving and loading
- CSV result export
- Automatic figure generation
- Unit tests for the main mathematical and algorithmic components

---

## 2. Recommended Software Environment

Recommended environment:

```text
Python 3.11+
PyTorch 2.x
Gymnasium
NumPy
Pandas
PyArrow
PyYAML
Matplotlib
SciPy
pytest
```

A CUDA-capable GPU is optional. The project can run on CPU, although PPO training will generally be faster on a GPU.

---

## 3. Project Structure

```text
DLM-HiLAC/
├── README.md                       # English README
├── README_FA.md                    # Persian README
├── pyproject.toml
├── requirements.txt
│
├── configs/
│   ├── default.yaml                # Main configuration
│   └── scenarios/
│       ├── arrival_rate.yaml
│       ├── bandwidth.yaml
│       ├── edge_storage.yaml
│       └── network_latency.yaml
│
├── data/
│   ├── raw/
│   │   └── shanghai_telecom/       # Place the raw trace here
│   └── processed/                  # Processed workload files
│
├── docs/
│   ├── SETUP_FA.md                 # Persian installation guide
│   ├── USAGE_FA.md                 # Persian usage guide
│   └── ARCHITECTURE_FA.md          # Persian architecture guide
│
├── scripts/
│   ├── preprocess_dataset.py
│   ├── train_hilac.py
│   └── evaluate.py
│
├── src/hilac_dlm/
│   ├── agents/
│   │   ├── baselines.py            # LYADRL / BRPS research baselines
│   │   ├── networks.py             # Actor, Critic, GRU-related networks
│   │   └── ppo.py                  # PPO, rollout and GAE logic
│   │
│   ├── core/
│   │   ├── constraints.py          # Hard constraints and feasibility
│   │   ├── entities.py             # Main entities and action structures
│   │   ├── lyapunov.py             # Virtual queue controller
│   │   ├── models.py               # Delay, energy, freshness, utility, etc.
│   │   ├── reconfiguration.py      # Trigger/Gain/Hysteresis logic
│   │   └── selection.py            # Urgency and Top-K selection
│   │
│   ├── data/
│   │   └── shanghai.py             # Shanghai Telecom preprocessing
│   │
│   ├── envs/
│   │   └── iot_edge_cloud.py       # Main IoT–Edge–Cloud environment
│   │
│   ├── experiments/
│   │   ├── plots.py
│   │   └── runner.py
│   │
│   ├── utils/
│   │   ├── config.py
│   │   └── seeding.py
│   │
│   └── cli.py                      # Command-line interface
│
├── tests/
│   ├── test_environment.py
│   ├── test_lyapunov.py
│   ├── test_models.py
│   ├── test_ppo_shapes.py
│   ├── test_privacy_mask.py
│   └── test_selection.py
│
├── checkpoints/
└── results/
    ├── raw/
    ├── aggregated/
    └── figures/
```

---

## 4. Installation

### 4.1 Clone or extract the project

Move into the project directory:

```bash
cd DLM-HiLAC
```

### 4.2 Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### 4.3 Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4.4 Install the project

Recommended editable installation:

```bash
pip install -e .
```

Alternatively:

```bash
pip install -r requirements.txt
pip install -e .
```

---

## 5. Verify the Installation

Run the unit tests:

```bash
pytest -q
```

If the tests complete successfully, the main mathematical models, masks, Lyapunov controller, environment and neural-network interfaces are working correctly.

---

## 6. Quick Start Without the Real Dataset

The fastest way to verify the full training pipeline is to use the synthetic workload mode.

### Train DLM-HiLAC

```bash
hilac-dlm train \
  --config configs/default.yaml \
  --synthetic
```

On Windows PowerShell, you can also write the command on one line:

```powershell
hilac-dlm train --config configs/default.yaml --synthetic
```

The trained checkpoint is stored in the `checkpoints/` directory according to the current configuration.

---

## 7. Evaluate a Trained Checkpoint

```bash
hilac-dlm evaluate \
  --config configs/default.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

Windows PowerShell:

```powershell
hilac-dlm evaluate --config configs/default.yaml --checkpoint checkpoints/hilac_dlm.pt --synthetic
```

The evaluation process calculates the main metrics, including:

```text
Data Freshness
End-to-End Delay
Energy Consumption
```

and writes the results to the configured output folders.

---

## 8. Running Thesis Evaluation Scenarios

The project provides four main scenario configuration files.

### 8.1 Data Arrival Rate

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/arrival_rate.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

### 8.2 Edge Storage Capacity

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/edge_storage.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

### 8.3 Network Bandwidth

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/bandwidth.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

### 8.4 Network Latency

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/network_latency.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

The intended experimental rule is to vary only the independent variable associated with the current scenario while keeping the remaining settings fixed.

---

## 9. Using the Shanghai Telecom Trace

The original Shanghai Telecom dataset is **not included** in this repository because it was not supplied with the thesis package used to build this implementation.

Place your raw CSV file inside:

```text
data/raw/shanghai_telecom/
```

For example:

```text
data/raw/shanghai_telecom/telecom.csv
```

Then preprocess it:

```bash
hilac-dlm preprocess \
  --input data/raw/shanghai_telecom/telecom.csv \
  --output data/processed/shanghai_workload.parquet \
  --slot-minutes 10
```

The loader attempts to recognize several common column names automatically. If your copy of the dataset uses different headers, update the column-mapping logic in:

```text
src/hilac_dlm/data/shanghai.py
```

The trace is used to derive realistic temporal and spatial workload behavior. Parameters that are not present in the original dataset—such as node storage capacity, processing capacity, energy budgets, data priority, reliability requirements and privacy level—remain controlled simulator parameters.

---

## 10. DLM-HiLAC Decision Flow

At each decision interval, the framework follows this overall sequence:

```text
New workload arrives
        ↓
Create / update micro-batches
        ↓
Calculate age and freshness
        ↓
Calculate context-aware utility
        ↓
Calculate waiting debt and urgency
        ↓
Select Top-K active micro-batches
        ↓
Build state from data, nodes, links and queues
        ↓
GRU temporal encoding
        ↓
Build feasible-action masks
        ↓
Hierarchical Actor selects an action
        ↓
Reconfiguration gate checks migration decisions
        ↓
Execute lifecycle operation
        ↓
Calculate delay, energy, traffic and reliability
        ↓
Update Lyapunov virtual queues
        ↓
Calculate constraint-aware reward
        ↓
Store transition in rollout buffer
        ↓
GAE + PPO update
```

During evaluation, the PPO update stage is disabled and the trained policy is used in inference mode.

---

## 11. Hierarchical Action Space

A lifecycle decision may contain the following components:

```text
operation
 ├── Retain
 ├── Process
 ├── Transfer
 ├── Archive
 └── Discard

destination
reduction level
retention class
replica count
```

Not every component is meaningful for every operation.

For example, when the selected operation is `Discard`, a destination or replica count should not be sampled. The implementation therefore uses conditional action heads rather than treating every combination as one large flat categorical action space.

This reduces the number of invalid action combinations and makes the policy more scalable.

---

## 12. Hard Constraints and Action Masking

Constraints that must never be violated are handled before policy sampling whenever possible.

Examples include:

```text
storage capacity
privacy restrictions
destination availability
lifecycle compatibility
critical reliability feasibility
```

These conditions are represented through feasibility masks so invalid actions are removed from the selectable action set.

This is intentionally different from simply assigning a large negative reward after an invalid decision.

---

## 13. Lyapunov Long-Term Constraint Controller

Long-term resource constraints are represented using virtual queues.

The current implementation tracks constraint debt related to areas such as:

```text
energy consumption
communication traffic
freshness violations
```

When a system repeatedly exceeds a long-term budget, the corresponding virtual queue grows. That queue then increases the effective pressure of the constraint in subsequent decisions.

This lets the framework adapt constraint pressure over time rather than relying only on fixed penalty coefficients.

---

## 14. Top-K and Starvation Prevention

Processing every active data item with the full policy can become expensive as the environment grows.

DLM-HiLAC therefore selects a limited number of high-urgency micro-batches using Top-K selection.

The urgency calculation can include:

```text
priority
normalized age
storage pressure
recent demand
waiting debt
```

Waiting debt increases when a micro-batch has not been selected for several decision intervals. This reduces the risk that low-priority items are ignored forever.

Information about non-selected micro-batches can still be represented through aggregated global statistics.

---

## 15. Online Reconfiguration Control

Migration and replication decisions are additionally controlled by the reconfiguration layer.

The main logic is:

```text
Trigger
   ↓
Candidate policy decision
   ↓
Gain calculation
   ↓
Hysteresis threshold
   ↓
Migration budget
   ↓
Minimum dwell time
   ↓
Execute or keep current placement
```

The purpose of this mechanism is to avoid repeated unnecessary migrations caused by small temporary fluctuations in network or resource conditions.

---

## 16. Baseline Implementations

The repository contains implementations for:

```text
DLM-HiLAC
LYADRL
BRPS
```

All methods should be evaluated under the same simulator configuration whenever they are compared.

This means they should receive the same:

```text
workload trace
topology
initial resource state
network conditions
simulation duration
metric definitions
random seed policy
```

The baseline code in this project is intended for controlled research comparison inside this common environment.

---

## 17. Configuration

Most experimental values should be changed through YAML files instead of editing source code.

Main configuration:

```text
configs/default.yaml
```

Scenario configurations:

```text
configs/scenarios/arrival_rate.yaml
configs/scenarios/edge_storage.yaml
configs/scenarios/bandwidth.yaml
configs/scenarios/network_latency.yaml
```

This makes experiments easier to reproduce and prevents accidental changes to unrelated variables.

---

## 18. Reproducibility

For research experiments, keep random seeds fixed and record them with each result.

The project includes reproducibility utilities for Python, NumPy and PyTorch.

When reporting final thesis results, it is recommended to save at least:

```text
configuration file
random seed
checkpoint
raw metric CSV
aggregated results
plots
software versions
hardware information
```

This is especially important when comparing PPO-based methods because stochastic training can produce different results across independent runs.

---

## 19. Results and Figures

Generated outputs are organized under:

```text
results/
├── raw/
├── aggregated/
└── figures/
```

Recommended workflow:

```text
Run experiment
      ↓
Save raw results
      ↓
Aggregate repeated runs
      ↓
Generate figures
      ↓
Use the generated values in Chapter 4
```

The code is intentionally designed not to embed fabricated or pre-written numerical results. Final thesis tables and plots should be generated from actual simulation runs.

---

## 20. Checkpoints

Model checkpoints are stored in:

```text
checkpoints/
```

A checkpoint is useful for:

- continuing interrupted training
- evaluating a fixed trained policy
- running multiple evaluation scenarios with the same policy
- preserving the exact model used to generate reported thesis results

---

## 21. Tests

The `tests/` directory includes tests for important components such as:

```text
environment execution
freshness and model calculations
Lyapunov queue updates
privacy/action masks
Top-K selection
PPO tensor shapes
```

Run all tests with:

```bash
pytest -q
```

For more verbose output:

```bash
pytest -v
```

---

## 22. Suggested Research Workflow

For thesis-quality experiments, the recommended order is:

```text
1. Install the project
2. Run all unit tests
3. Run a small synthetic smoke test
4. Inspect training logs
5. Preprocess Shanghai Telecom
6. Freeze the final configuration
7. Train DLM-HiLAC
8. Train or configure baselines under the same environment
9. Run repeated evaluations with fixed seeds
10. Execute the four thesis scenarios
11. Export raw CSV results
12. Aggregate results
13. Generate plots
14. Update Chapter 4 using the actual outputs
```

Do not manually modify final result numbers after they are generated. If an experiment changes, rerun it and regenerate the corresponding tables and figures.

---

## 23. Important Limitations

This project is a **research simulator**, not a production IoT platform.

Important limitations include:

- The real Shanghai Telecom dataset is not bundled with the project.
- Infrastructure variables missing from the dataset are simulation parameters.
- Cryptographic security mechanisms are outside the current decision algorithm.
- Baseline implementations are research reimplementations, not official upstream code.
- Simulation conclusions depend on the selected resource models and experiment parameters.
- Large-scale environments may require further optimization of state construction, candidate destinations and Top-K size.

---

## 24. Persian Documentation

Detailed Persian documentation is included:

```text
docs/SETUP_FA.md
docs/USAGE_FA.md
docs/ARCHITECTURE_FA.md
```

The source-code comments and explanatory docstrings are also written in Persian to make the implementation easier to follow for Persian-speaking researchers and students.

---

## 25. License and Academic Use

This repository is intended primarily for academic research, thesis implementation, experimentation and reproducibility.

Before publishing or redistributing the project, add the license that matches the intended use of the code and verify the redistribution terms of any external dataset or third-party dependency.

When using results from this implementation in a thesis or paper, clearly report the exact configuration, dataset preprocessing procedure, hardware/software environment, number of runs and random seeds used to generate the results.

---

## 26. Summary

DLM-HiLAC combines adaptive data lifecycle management with constrained deep reinforcement learning in an IoT–Edge–Cloud environment.

Its core implementation can be summarized as:

```text
Trace-driven IoT workload
        +
Micro-batching
        +
Context-aware data utility
        +
Top-K urgency selection
        +
GRU temporal encoding
        +
Hierarchical PPO Actor–Critic
        +
Hard action masking
        +
Lyapunov long-term constraint control
        +
Online reconfiguration protection
        =
DLM-HiLAC
```

For installation details in Persian, see `docs/SETUP_FA.md`.
For usage details in Persian, see `docs/USAGE_FA.md`.
For the architecture mapping in Persian, see `docs/ARCHITECTURE_FA.md`.
