"""
Train / tune proposed Power State Management (PSM) methods strictly on NASA-80%
(`Tugas_Project/nasa-80-front.json`) and evaluate on NASA-20% (`Tugas_Project/nasa-20-back.json`).
Generates Figure 12 and Figure 13 for Tugas 2.
"""

import json
import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from SPARS.Simulator.Simulator import Simulator
from SPARS.Simulator.Algo.psm_proposed import EASYRLPolicy

logging.getLogger("runner").setLevel(logging.WARNING)

PLATFORM_NASA = "Tugas_Project/platform-nasa.json"
WORKLOAD_TRAIN = "Tugas_Project/nasa-80-front.json"
WORKLOAD_TEST = "Tugas_Project/nasa-20-back.json"


def run_eval(workload_path, platform_path, algorithm, timeout_sec=None, overrun_policy="terminate"):
    sim = Simulator(
        workload_path=workload_path,
        platform_path=platform_path,
        start_time=0,
        algorithm=algorithm,
        overrun_policy=overrun_policy,
        rl=False,
        timeout=timeout_sec,
    )
    sim.start_simulator()
    while sim.is_running:
        sim.advance()
    wt = [j["start_time"] - j["subtime"] for j in sim.Monitor.jobs_execution_log]
    avg_wt = float(np.mean(wt)) if wt else 0.0
    total_wt = float(np.sum(wt)) if wt else 0.0
    total_waste = float(sum(e["energy_waste"] for e in sim.Monitor.energy))
    total_energy = float(sum(e["energy_consumption"] for e in sim.Monitor.energy))
    return {
        "avg_waiting_time": avg_wt,
        "total_waiting_time": total_wt,
        "total_energy_waste": total_waste,
        "total_energy_consumption": total_energy,
        "num_jobs": len(wt),
    }


def train_tabular_rl_on_nasa80(seed=42, epochs=2, lr=0.15, gamma=0.90):
    """
    Train Tabular Q-Learning agent strictly on NASA-80% (`nasa-80-front.json`).
    To keep training fast and faithful, we run online Q-updates at each scheduling
    step using incremental wasted energy and waiting queue pressure as reward signal
    (matching the SCA25 reward formulation: r = -alpha * delta_E_waste - beta * delta_wait).
    """
    print("=== Training Tabular RL Agent (EASYRLPolicy) on NASA-80% ===", flush=True)
    rng = np.random.default_rng(seed)
    n_actions = len(EASYRLPolicy.ACTION_SPACE)
    qtable = {}

    for ep in range(epochs):
        eps = max(0.05, 0.30 * (0.5 ** ep))
        sim = Simulator(
            workload_path=WORKLOAD_TRAIN,
            platform_path=PLATFORM_NASA,
            start_time=0,
            algorithm="easy_rl_psm",
            overrun_policy="terminate",
            rl=False,
            timeout=300,
        )
        algo = sim.scheduler.algorithm
        algo.qtable = qtable

        # Track previous state/action and cumulative metrics for incremental reward
        prev_state = None
        prev_action = None
        prev_waste = 0.0
        prev_wait_sum = 0.0
        prev_jobs_done = 0

        # Monkey-patch _select_action for epsilon-greedy exploration during training
        def _train_select(state_key):
            nonlocal prev_state, prev_action, prev_waste, prev_wait_sum, prev_jobs_done
            if state_key not in qtable:
                qtable[state_key] = [0.0] * n_actions

            cur_waste = sum(e["energy_waste"] for e in sim.Monitor.energy)
            cur_jobs = sim.Monitor.jobs_execution_log
            cur_wait_sum = prev_wait_sum
            if len(cur_jobs) > prev_jobs_done:
                for j in cur_jobs[prev_jobs_done:]:
                    cur_wait_sum += (j["start_time"] - j["subtime"])
                prev_jobs_done = len(cur_jobs)

            if prev_state is not None and prev_action is not None:
                d_waste = max(0.0, cur_waste - prev_waste) / 1e6  # MJ
                d_wait = max(0.0, cur_wait_sum - prev_wait_sum) / 100.0  # scaled seconds
                # Balanced reward (SCA25-inspired: penalize wasted energy + waiting time)
                reward = -(0.6 * d_waste + 0.4 * d_wait)
                best_next = max(qtable[state_key])
                old_q = qtable[prev_state][prev_action]
                qtable[prev_state][prev_action] = old_q + lr * (reward + gamma * best_next - old_q)

            prev_waste = cur_waste
            prev_wait_sum = cur_wait_sum

            if rng.random() < eps:
                a_idx = int(rng.integers(0, n_actions))
            else:
                a_idx = int(np.argmax(qtable[state_key]))

            prev_state = state_key
            prev_action = a_idx
            return EASYRLPolicy.ACTION_SPACE[a_idx]

        algo._select_action = _train_select
        sim.start_simulator()
        while sim.is_running:
            sim.advance()

        wt = [j["start_time"] - j["subtime"] for j in sim.Monitor.jobs_execution_log]
        total_waste = sum(e["energy_waste"] for e in sim.Monitor.energy)
        print(
            f"  Epoch {ep+1}/{epochs} (eps={eps:.2f}): "
            f"NASA-80% WastedEnergy={total_waste/1e6:.2f} MJ, AvgWait={np.mean(wt):.2f} s, "
            f"StatesLearned={len(qtable)}",
            flush=True,
        )

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/rl_qtable.json", "w", encoding="utf-8") as f:
        json.dump(qtable, f, indent=2)
    print("Saved learned Q-table to outputs/rl_qtable.json", flush=True)
    return qtable


def plot_nasa20_comparison(df_all, metric_col, ylabel, title, out_path, fmt="%.1f", scale_y=1.0):
    labels = df_all["label"].tolist()
    values = df_all[metric_col].tolist()
    is_proposed = df_all["is_proposed"].tolist()

    fig, ax = plt.subplots(figsize=(13, 5.5))
    idx = np.arange(len(labels))
    colors = ["#E45756" if p else "#4C78A8" for p in is_proposed]
    bars = ax.bar(idx, [v / scale_y for v in values], width=0.72, color=colors, edgecolor="black", linewidth=0.6)

    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=9, rotation=20, ha="right")
    ax.set_xlabel("Power State Management Policy (Timeout in minutes & Proposed Methods)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for rect, v in zip(bars, values):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            h,
            fmt % (v / scale_y),
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    import matplotlib.patches as mpatches
    legend_handles = [
        mpatches.Patch(color="#4C78A8", label="Baseline Timeout Policy (EASY Auto)"),
        mpatches.Patch(color="#E45756", label="Proposed PSM Methods (EASY Auto)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9.5)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    # 1. Train RL on NASA-80%
    train_tabular_rl_on_nasa80(seed=42, epochs=2)

    # 2. Evaluate proposed methods on NASA-20% (test set)
    print("\n=== Evaluating Proposed Methods on NASA-20% (Test Set) ===", flush=True)
    proposed_specs = [
        ("Adaptive\nBuffer", "easy_adaptive_buffer"),
        ("Predictive\nEWMA", "easy_predictive_ewma"),
        ("RL-PSM\n(Q-Learn)", "easy_rl_psm"),
    ]
    prop_rows = []
    for label, algo_name in proposed_specs:
        res = run_eval(WORKLOAD_TEST, PLATFORM_NASA, algo_name)
        res["label"] = label
        res["algorithm"] = algo_name
        res["is_proposed"] = True
        prop_rows.append(res)
        print(
            f"  {algo_name:22s}: WastedEnergy={res['total_energy_waste']/1e6:.2f} MJ, "
            f"AvgWait={res['avg_waiting_time']:.2f} s",
            flush=True,
        )

    # 3. Combine with NASA-20% baseline
    df_base = pd.read_csv("outputs/tugas2_nasa20_baseline.csv")
    df_base["label"] = df_base["timeout_min"].astype(str)
    df_base["algorithm"] = "easy_auto"
    df_base["is_proposed"] = False

    df_prop = pd.DataFrame(prop_rows)
    cols = ["label", "algorithm", "is_proposed", "total_energy_waste", "avg_waiting_time", "total_waiting_time", "total_energy_consumption", "num_jobs"]
    df_all = pd.concat([df_base[cols], df_prop[cols]], ignore_index=True)
    df_all.to_csv("outputs/tugas2_nasa20_full_comparison.csv", index=False)

    # 4. Plot Figure 12 & Figure 13 for NASA-20%
    plot_nasa20_comparison(
        df_all,
        "total_energy_waste",
        "Total Wasted Energy (GJ)",
        "Figure 12 (NASA-20%): Total Wasted Energy — Timeout Policies vs Proposed PSM Methods",
        "outputs/Tugas2_Figure12_NASA20_WastedEnergy.png",
        fmt="%.2f",
        scale_y=1e9,
    )
    plot_nasa20_comparison(
        df_all,
        "avg_waiting_time",
        "Average Job Waiting Time (seconds)",
        "Figure 13 (NASA-20%): Average Job Waiting Time — Timeout Policies vs Proposed PSM Methods",
        "outputs/Tugas2_Figure13_NASA20_WaitingTime.png",
        fmt="%.1f",
        scale_y=1.0,
    )
    print("\nSaved Tugas 2 Figure 12 & Figure 13 to outputs/!", flush=True)


if __name__ == "__main__":
    main()
