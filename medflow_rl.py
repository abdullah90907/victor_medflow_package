
"""
MedFlow-RL: RL-Based Decision Support for Dynamic Multi-Stage Diagnostic Scheduling

A small research-style prototype inspired by dynamic hybrid flow-shop scheduling work,
adapted to health informatics and decision support.

This script simulates a diagnostic center with dynamic patient arrivals and parallel
resources across three stages:
    1) Triage
    2) Imaging / Lab
    3) Specialist Review

It compares rule-based schedulers with a lightweight Q-learning rule selector.

Author: OpenAI-generated prototype for Abdullah Siddique
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------
# Core simulation data models
# -----------------------------
STAGE_NAMES = ["Triage", "Imaging", "Review"]
MACHINES_PER_STAGE = [2, 3, 2]
URGENT_PROB = 0.28


@dataclass
class Patient:
    patient_id: int
    arrival_time: float
    urgent: int
    service_times: List[float]
    due_time: float
    stage_enter_times: List[Optional[float]] = field(default_factory=lambda: [None, None, None])
    stage_start_times: List[Optional[float]] = field(default_factory=lambda: [None, None, None])
    completion_time: Optional[float] = None


def generate_patients(
    n_patients: int,
    seed: int,
    arrival_rate: float = 0.45,
) -> List[Patient]:
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(scale=1.0 / arrival_rate, size=n_patients))
    patients: List[Patient] = []

    for i in range(n_patients):
        urgent = int(rng.random() < URGENT_PROB)

        # Service times in minutes-like units
        triage = max(2, rng.normal(6, 1.2))
        imaging = max(4, rng.normal(14 if urgent else 11, 2.5))
        review = max(3, rng.normal(9 if urgent else 7, 1.8))

        service_times = [float(triage), float(imaging), float(review)]
        total_service = sum(service_times)

        slack = rng.uniform(10, 16) if urgent else rng.uniform(18, 28)
        due_time = float(arrivals[i] + total_service + slack)

        patients.append(
            Patient(
                patient_id=i,
                arrival_time=float(arrivals[i]),
                urgent=urgent,
                service_times=service_times,
                due_time=due_time,
            )
        )
    return patients


def rule_fcfs(queue: List[int], stage_idx: int, patients: Dict[int, Patient], now: float) -> int:
    return min(queue, key=lambda pid: patients[pid].stage_enter_times[stage_idx] or now)


def rule_spt(queue: List[int], stage_idx: int, patients: Dict[int, Patient], now: float) -> int:
    return min(queue, key=lambda pid: sum(patients[pid].service_times[stage_idx:]))


def rule_urgent(queue: List[int], stage_idx: int, patients: Dict[int, Patient], now: float) -> int:
    def score(pid: int) -> float:
        p = patients[pid]
        waited = now - (p.stage_enter_times[stage_idx] or now)
        remaining = sum(p.service_times[stage_idx:])
        due_slack = p.due_time - now - remaining
        # Higher is better
        return 4.5 * p.urgent + 0.18 * waited - 0.06 * due_slack - 0.04 * remaining
    return max(queue, key=score)


RULES = {
    "fcfs": rule_fcfs,
    "spt": rule_spt,
    "urgent": rule_urgent,
}


class QRuleSelector:
    """
    Lightweight tabular Q-learning over discrete state bins.
    Action space: choose which dispatching rule to use at a decision point.
    """

    def __init__(
        self,
        alpha: float = 0.18,
        gamma: float = 0.92,
        epsilon: float = 0.20,
        seed: int = 0,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        self.rng = random.Random(seed)
        self.action_names = ["fcfs", "spt", "urgent"]

    def _state(
        self,
        stage_idx: int,
        queues: List[List[int]],
        busy_ratio: float,
        patients: Dict[int, Patient],
        now: float,
    ) -> Tuple[int, int, int, int]:
        q_len = len(queues[stage_idx])
        q_bin = 0 if q_len <= 1 else 1 if q_len <= 4 else 2
        urgent_waiting = int(any(patients[pid].urgent for pid in queues[stage_idx]))
        congestion_bin = 0 if busy_ratio < 0.45 else 1 if busy_ratio < 0.8 else 2

        avg_wait = 0.0
        if queues[stage_idx]:
            waits = [now - (patients[pid].stage_enter_times[stage_idx] or now) for pid in queues[stage_idx]]
            avg_wait = float(np.mean(waits))
        wait_bin = 0 if avg_wait < 3 else 1 if avg_wait < 8 else 2

        return (stage_idx, q_bin, urgent_waiting + congestion_bin, wait_bin)

    def choose_action(
        self,
        stage_idx: int,
        queues: List[List[int]],
        busy_ratio: float,
        patients: Dict[int, Patient],
        now: float,
        training: bool = False,
    ) -> Tuple[str, Tuple[int, int, int, int]]:
        state = self._state(stage_idx, queues, busy_ratio, patients, now)
        if state not in self.q:
            self.q[state] = np.zeros(len(self.action_names), dtype=float)

        if training and self.rng.random() < self.epsilon:
            idx = self.rng.randrange(len(self.action_names))
        else:
            idx = int(np.argmax(self.q[state]))
        return self.action_names[idx], state

    def update(
        self,
        state: Tuple[int, int, int, int],
        action_name: str,
        reward: float,
        next_state: Tuple[int, int, int, int],
    ) -> None:
        if state not in self.q:
            self.q[state] = np.zeros(len(self.action_names), dtype=float)
        if next_state not in self.q:
            self.q[next_state] = np.zeros(len(self.action_names), dtype=float)

        a_idx = self.action_names.index(action_name)
        best_next = float(np.max(self.q[next_state]))
        td_target = reward + self.gamma * best_next
        self.q[state][a_idx] += self.alpha * (td_target - self.q[state][a_idx])


def compute_busy_ratio(machines_busy_until: List[List[float]], now: float) -> float:
    total = sum(len(stage) for stage in machines_busy_until)
    busy = sum(1 for stage in machines_busy_until for t in stage if t > now + 1e-9)
    return busy / total if total else 0.0


def run_episode(
    policy_name: str,
    seed: int,
    n_patients: int = 90,
    q_agent: Optional[QRuleSelector] = None,
    training: bool = False,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    patients_list = generate_patients(n_patients=n_patients, seed=seed)
    patients = {p.patient_id: p for p in patients_list}

    # Event state
    future_arrivals = sorted(patients_list, key=lambda p: p.arrival_time)
    arrival_idx = 0
    queues: List[List[int]] = [[], [], []]
    in_service: List[List[Optional[int]]] = [[None] * m for m in MACHINES_PER_STAGE]
    busy_until: List[List[float]] = [[0.0] * m for m in MACHINES_PER_STAGE]
    now = 0.0
    completed = 0

    # For RL updates
    last_state_action: Optional[Tuple[Tuple[int, int, int, int], str]] = None
    episode_reward_total = 0.0

    def dispatch(stage_idx: int) -> None:
        nonlocal last_state_action, episode_reward_total
        while queues[stage_idx]:
            free_machine = None
            for machine_idx, t in enumerate(busy_until[stage_idx]):
                if t <= now + 1e-9 and in_service[stage_idx][machine_idx] is None:
                    free_machine = machine_idx
                    break
            if free_machine is None:
                return

            if policy_name == "rl":
                assert q_agent is not None
                busy_ratio = compute_busy_ratio(busy_until, now)
                action_name, state = q_agent.choose_action(
                    stage_idx=stage_idx,
                    queues=queues,
                    busy_ratio=busy_ratio,
                    patients=patients,
                    now=now,
                    training=training,
                )
                pid = RULES[action_name](queues[stage_idx], stage_idx, patients, now)
                # Immediate reward proxy
                p = patients[pid]
                waited = now - (p.stage_enter_times[stage_idx] or now)
                remaining = sum(p.service_times[stage_idx:])
                reward = 2.2 * p.urgent + 0.22 * waited - 0.05 * remaining - 0.18 * len(queues[stage_idx])
                episode_reward_total += reward

                next_busy_ratio = compute_busy_ratio(busy_until, now)
                next_state = q_agent._state(stage_idx, queues, next_busy_ratio, patients, now)
                if training:
                    q_agent.update(state, action_name, reward, next_state)
                last_state_action = (state, action_name)
            else:
                pid = RULES[policy_name](queues[stage_idx], stage_idx, patients, now)

            queues[stage_idx].remove(pid)
            p = patients[pid]
            p.stage_start_times[stage_idx] = now
            in_service[stage_idx][free_machine] = pid
            busy_until[stage_idx][free_machine] = now + p.service_times[stage_idx]

    while completed < n_patients:
        next_arrival_time = (
            future_arrivals[arrival_idx].arrival_time if arrival_idx < len(future_arrivals) else math.inf
        )
        next_completion_time = math.inf
        for s_idx, stage in enumerate(busy_until):
            for m_idx, end_t in enumerate(stage):
                if in_service[s_idx][m_idx] is not None and end_t < next_completion_time:
                    next_completion_time = end_t

        now = min(next_arrival_time, next_completion_time)
        if now == math.inf:
            break

        # Handle completions first at this time
        for stage_idx in range(len(STAGE_NAMES)):
            for machine_idx in range(len(in_service[stage_idx])):
                pid = in_service[stage_idx][machine_idx]
                if pid is not None and busy_until[stage_idx][machine_idx] <= now + 1e-9:
                    in_service[stage_idx][machine_idx] = None
                    p = patients[pid]
                    next_stage = stage_idx + 1
                    if next_stage < len(STAGE_NAMES):
                        p.stage_enter_times[next_stage] = now
                        queues[next_stage].append(pid)
                    else:
                        p.completion_time = now
                        completed += 1

        # Handle arrivals at this time
        while arrival_idx < len(future_arrivals) and future_arrivals[arrival_idx].arrival_time <= now + 1e-9:
            p = future_arrivals[arrival_idx]
            p.stage_enter_times[0] = now
            queues[0].append(p.patient_id)
            arrival_idx += 1

        # Dispatch across all stages
        for stage_idx in range(len(STAGE_NAMES)):
            dispatch(stage_idx)

    # Metrics
    rows = []
    tardiness_values = []
    urgent_tardiness_values = []
    turnaround_values = []
    resource_busy = [0.0, 0.0, 0.0]
    for p in patients.values():
        for s_idx in range(len(STAGE_NAMES)):
            if p.stage_start_times[s_idx] is not None:
                resource_busy[s_idx] += p.service_times[s_idx]
        tardiness = max(0.0, (p.completion_time or now) - p.due_time)
        turnaround = (p.completion_time or now) - p.arrival_time
        tardiness_values.append(tardiness)
        turnaround_values.append(turnaround)
        if p.urgent:
            urgent_tardiness_values.append(tardiness)
        rows.append(
            {
                "patient_id": p.patient_id,
                "urgent": p.urgent,
                "arrival_time": round(p.arrival_time, 3),
                "completion_time": round((p.completion_time or now), 3),
                "turnaround_time": round(turnaround, 3),
                "tardiness": round(tardiness, 3),
            }
        )

    makespan = max((p.completion_time or 0.0) for p in patients.values())
    total_machine_time = makespan * sum(MACHINES_PER_STAGE)
    utilization = sum(resource_busy) / total_machine_time if total_machine_time > 0 else 0.0
    weighted_tardiness = sum((3 if p.urgent else 1) * max(0.0, (p.completion_time or now) - p.due_time) for p in patients.values())

    metrics = {
        "policy": policy_name,
        "avg_turnaround": float(np.mean(turnaround_values)),
        "avg_tardiness": float(np.mean(tardiness_values)),
        "urgent_avg_tardiness": float(np.mean(urgent_tardiness_values)) if urgent_tardiness_values else 0.0,
        "weighted_tardiness": float(weighted_tardiness),
        "utilization": float(utilization),
        "makespan": float(makespan),
        "episode_reward_total": float(episode_reward_total),
    }
    return metrics, pd.DataFrame(rows)


def train_rl_agent(
    episodes: int = 140,
    base_seed: int = 1000,
    n_patients: int = 90,
) -> Tuple[QRuleSelector, pd.DataFrame]:
    agent = QRuleSelector(alpha=0.20, gamma=0.92, epsilon=0.22, seed=42)
    history = []
    for ep in range(episodes):
        seed = base_seed + ep
        metrics, _ = run_episode(policy_name="rl", seed=seed, n_patients=n_patients, q_agent=agent, training=True)
        history.append({"episode": ep + 1, "reward": metrics["episode_reward_total"]})
        # Simple epsilon decay
        agent.epsilon = max(0.04, agent.epsilon * 0.985)
    return agent, pd.DataFrame(history)


def evaluate_policies(
    agent: QRuleSelector,
    eval_seeds: List[int],
    n_patients: int = 90,
) -> pd.DataFrame:
    all_metrics = []
    for policy in ["fcfs", "spt", "urgent", "rl"]:
        for seed in eval_seeds:
            metrics, _ = run_episode(
                policy_name=policy,
                seed=seed,
                n_patients=n_patients,
                q_agent=agent if policy == "rl" else None,
                training=False,
            )
            metrics["seed"] = seed
            all_metrics.append(metrics)
    return pd.DataFrame(all_metrics)


def save_plots(history_df: pd.DataFrame, summary_df: pd.DataFrame, output_dir: Path) -> None:
    # Training curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(history_df["episode"], history_df["reward"])
    plt.xlabel("Episode")
    plt.ylabel("Episode Reward")
    plt.title("RL Training Reward Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "training_reward_curve.png", dpi=180)
    plt.close()

    # Comparison charts
    chart_metrics = [
        ("weighted_tardiness", "Weighted Tardiness"),
        ("urgent_avg_tardiness", "Urgent-Case Avg Tardiness"),
        ("avg_turnaround", "Average Turnaround Time"),
        ("utilization", "Resource Utilization"),
    ]
    for metric_key, title in chart_metrics:
        plt.figure(figsize=(7, 4.2))
        ordered = summary_df.sort_values(metric_key, ascending=(metric_key == "utilization"))
        plt.bar(ordered["policy"], ordered[metric_key])
        plt.xlabel("Policy")
        plt.ylabel(title)
        plt.title(title + " by Policy")
        plt.tight_layout()
        filename = metric_key + ".png"
        plt.savefig(output_dir / filename, dpi=180)
        plt.close()


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    agent, history_df = train_rl_agent(episodes=150, base_seed=1200, n_patients=90)
    eval_seeds = [200, 201, 202, 203, 204, 205, 206, 207]
    results_df = evaluate_policies(agent, eval_seeds=eval_seeds, n_patients=90)
    summary_df = (
        results_df.groupby("policy", as_index=False)
        .agg(
            avg_turnaround=("avg_turnaround", "mean"),
            avg_tardiness=("avg_tardiness", "mean"),
            urgent_avg_tardiness=("urgent_avg_tardiness", "mean"),
            weighted_tardiness=("weighted_tardiness", "mean"),
            utilization=("utilization", "mean"),
            makespan=("makespan", "mean"),
        )
        .round(3)
    )

    history_df.to_csv(output_dir / "training_history.csv", index=False)
    results_df.to_csv(output_dir / "policy_results_by_seed.csv", index=False)
    summary_df.to_csv(output_dir / "policy_summary.csv", index=False)

    # Save one sample patient-level run for inspection
    _, sample_df = run_episode(policy_name="rl", seed=999, n_patients=90, q_agent=agent, training=False)
    sample_df.to_csv(output_dir / "sample_patient_results_rl.csv", index=False)

    save_plots(history_df, summary_df, output_dir)

    best_tardiness_policy = summary_df.sort_values("weighted_tardiness").iloc[0]["policy"]
    best_urgent_policy = summary_df.sort_values("urgent_avg_tardiness").iloc[0]["policy"]
    print("Saved outputs to:", output_dir)
    print(summary_df.to_string(index=False))
    print(f"\nBest weighted tardiness policy: {best_tardiness_policy}")
    print(f"Best urgent-case tardiness policy: {best_urgent_policy}")


if __name__ == "__main__":
    main()
