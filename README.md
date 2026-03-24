# MedFlow-RL: Adaptive Scheduling for Multi-Stage Diagnostic Flow

MedFlow-RL is a health informatics simulation project for real-time scheduling in a diagnostic center. It compares fixed dispatching rules against a lightweight reinforcement learning (RL) rule selector under continuous arrivals, urgency differences, and limited parallel resources.

## Visual Snapshot

| Training Dynamics | Weighted Tardiness by Policy |
|---|---|
| ![RL training reward curve](output/training_reward_curve.png) | ![Weighted tardiness comparison](output/weighted_tardiness.png) |

| Urgent-Case Tardiness | Average Turnaround |
|---|---|
| ![Urgent-case tardiness comparison](output/urgent_avg_tardiness.png) | ![Average turnaround comparison](output/avg_turnaround.png) |

| Resource Utilization |
|---|
| ![Resource utilization comparison](output/utilization.png) |

## Why This Project Matters

Dynamic scheduling in healthcare is difficult because system conditions shift constantly:

- Patients arrive continuously, not in fixed batches.
- Urgent and non-urgent cases compete for shared resources.
- Queue pressure changes across stages.
- A policy that works now may fail a few minutes later.

This project studies whether adaptive, state-aware scheduling improves decision quality compared with static heuristics.

## Problem Setup

The simulation models a three-stage diagnostic workflow:

1. Triage
2. Imaging / Lab
3. Specialist Review

Each stage has parallel service capacity:

- Triage: 2 machines
- Imaging / Lab: 3 machines
- Review: 2 machines

Patients are generated with stochastic arrivals and stage-level service times. Urgent cases are sampled with probability 0.28 and carry tighter due-time pressure.

## Policies Compared

The experiment evaluates four dispatching strategies:

1. FCFS: First-Come, First-Served.
2. SPT: Shortest Processing Time (remaining work).
3. Urgency Rule: prioritizes urgency and due-time stress.
4. RL Rule Selector: tabular Q-learning that chooses one of the above rules at each decision point.

## RL Formulation

The RL agent does not schedule patients directly. It performs meta-control by selecting the dispatching rule that should be applied in the current state.

State features (discretized):

- Current stage index
- Queue length bin
- Combined urgency/congestion indicator
- Average waiting-time bin

Action space:

- `fcfs`
- `spt`
- `urgent`

Learning setup:

- Q-learning with epsilon-greedy exploration
- Alpha = 0.20
- Gamma = 0.92
- Initial epsilon = 0.22 with decay to a floor of 0.04
- Training episodes = 150

Reward design balances urgency handling, waiting reduction, remaining workload, and queue pressure.

## Evaluation Protocol

- Patients per episode: 90
- Evaluation seeds: 200-207
- Policies evaluated on identical seeds for fair comparison

Metrics:

- Average turnaround time
- Average tardiness
- Urgent-case average tardiness
- Weighted tardiness (urgent penalty weight = 3)
- Resource utilization
- Makespan

## Key Results (from `output/policy_summary.csv`)

| Policy | Avg Turnaround | Avg Tardiness | Urgent Avg Tardiness | Weighted Tardiness | Utilization | Makespan |
|---|---:|---:|---:|---:|---:|---:|
| fcfs | 107.517 | 63.409 | 72.071 | 9404.606 | 0.842 | 387.757 |
| spt | 93.411 | 54.909 | 126.934 | 11403.165 | 0.841 | 388.321 |
| urgent | 109.616 | 65.472 | 41.994 | 8076.163 | 0.846 | 385.960 |
| rl | 108.895 | 64.706 | 51.931 | 8504.970 | 0.847 | 385.396 |

### Result Interpretation

- Best urgent-case protection: `urgent` (lowest urgent tardiness).
- Best system throughput proxy: `spt` (lowest average turnaround), but it heavily penalizes urgent patients.
- Best weighted tardiness: `urgent`, with `rl` as a strong second and better global balance than `fcfs`.
- Highest utilization and best makespan: `rl`, showing strong resource use while preserving urgency sensitivity better than `fcfs`/`spt`.

### Metric Visuals In Context

Weighted tardiness and urgent-case delay are the most decision-critical metrics for this setup:

![Weighted tardiness by policy](output/weighted_tardiness.png)

![Urgent-case average tardiness by policy](output/urgent_avg_tardiness.png)

Operational efficiency comparison:

![Average turnaround by policy](output/avg_turnaround.png)

![Resource utilization by policy](output/utilization.png)

## Outputs Generated

After running the main script, the `output/` folder contains:

- `training_history.csv`: reward history per training episode.
- `policy_results_by_seed.csv`: per-seed policy performance.
- `policy_summary.csv`: mean metrics by policy.
- `sample_patient_results_rl.csv`: patient-level results for one RL run.
- `training_reward_curve.png`: RL training trajectory.
- `weighted_tardiness.png`: weighted tardiness comparison.
- `urgent_avg_tardiness.png`: urgent-case delay comparison.
- `avg_turnaround.png`: turnaround comparison.
- `utilization.png`: utilization comparison.

## Project Structure

```text
victor_medflow_package/
|-- medflow_rl.py
|-- requirements.txt
|-- README.md
|-- project_summary.md
|-- professor_alignment.md
`-- output/
    |-- training_history.csv
    |-- policy_results_by_seed.csv
    |-- policy_summary.csv
    |-- sample_patient_results_rl.csv
    |-- training_reward_curve.png
    |-- weighted_tardiness.png
    |-- urgent_avg_tardiness.png
    |-- avg_turnaround.png
    `-- utilization.png
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the experiment:

```bash
python medflow_rl.py
```

## Technical Notes

- Built with: Python, NumPy, pandas, Matplotlib.
- Focus: simulation-based decision support, not clinical deployment.
- Data source: synthetic workloads for controlled benchmarking.

## Limitations

- Simplified clinical pathway (3 fixed stages).
- Synthetic arrivals and service-time distributions.
- Tabular RL policy selector instead of deep RL.
- No robustness modeling for downtime, staff shortage, or noisy estimates.

## High-Impact Next Extensions

1. Replace tabular Q-learning with DQN/PPO.
2. Add uncertainty stress tests (machine downtime, staffing shocks).
3. Add explainability traces for scheduling decisions.
4. Add fairness constraints across urgency cohorts.
5. Calibrate synthetic generators using real operational statistics.
