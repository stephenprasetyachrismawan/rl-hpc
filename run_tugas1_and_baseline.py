import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from SPARS.Simulator.Simulator import Simulator, run_simulation
from SPARS.Utils import log_output

# Suppress verbose simulation logs during batch runs
logging.getLogger("runner").setLevel(logging.WARNING)

TIMEOUTS_MIN = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]


def run_single(workload_path, platform_path, algorithm, timeout_sec, out_dir=None, overrun_policy="terminate"):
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
    if out_dir:
        log_output(sim, out_dir)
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


def plot_bar_metric(labels, values, xlabel, ylabel, title, out_path, highlight_idx=None, fmt="%.2f", scale_y=1.0):
    fig, ax = plt.subplots(figsize=(10, 5))
    idx = np.arange(len(labels))
    colors = ["#4C78A8"] * len(labels)
    if highlight_idx is not None:
        for i in highlight_idx:
            colors[i] = "#E45756"
    bars = ax.bar(idx, [v / scale_y for v in values], width=0.72, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=11)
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
            rotation=0,
        )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_gantt_chart(node_log_path, out_path, num_nodes=32, t_start=0, t_end=None, title="Gantt Chart (Timeout = 5 min)"):
    df = pd.read_csv(node_log_path)
    if t_end is None:
        t_end = float(df["finish_time"].max())

    # Filter to representative window
    df_win = df[(df["finish_time"] > t_start) & (df["start_time"] < t_end)].copy()

    state_colors = {
        -1: "#D3D3D3",  # idle (light gray)
        -2: "#E45756",  # switching_off (red)
        -3: "#54A24B",  # switching_on (green)
        -4: "#72B7B2",  # sleeping (light teal/blue)
    }

    rng = np.random.default_rng(42)
    job_colors = {}

    fig, ax = plt.subplots(figsize=(16, 8))
    for _, row in df_win.iterrows():
        nodes_str = str(row["nodes"]).strip()
        if not nodes_str or nodes_str == "nan":
            continue
        nodes = sorted(map(int, nodes_str.split()))
        st = max(float(row["start_time"]), t_start)
        ft = min(float(row["finish_time"]), t_end)
        if ft <= st:
            continue
        jid = int(row["job_id"])

        # Group contiguous nodes
        groups = []
        i = 0
        while i < len(nodes):
            s = nodes[i]
            e = s + 1
            while i + 1 < len(nodes) and nodes[i + 1] == e:
                i += 1
                e += 1
            groups.append((s, e - s))
            i += 1

        if jid in state_colors:
            color = state_colors[jid]
        else:
            if jid not in job_colors:
                job_colors[jid] = tuple(rng.uniform(0.25, 0.85, size=3))
            color = job_colors[jid]

        for y, h in groups:
            ax.broken_barh([(st, ft - st)], (y, h), facecolors=color, edgecolors="white", linewidth=0.5)
            if jid > 0 and (ft - st) > (t_end - t_start) * 0.015 and h >= 1:
                ax.text(
                    (st + ft) / 2.0,
                    y + h / 2.0,
                    str(jid),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="black",
                )

    # Plot job submission markers on top
    if "submission_time" in df_win.columns:
        sub_jobs = df_win[df_win["job_id"] > 0][["job_id", "submission_time"]].drop_duplicates()
        sub_jobs = sub_jobs[(sub_jobs["submission_time"] >= t_start) & (sub_jobs["submission_time"] <= t_end)]
        for _, r in sub_jobs.iterrows():
            ax.plot(r["submission_time"], num_nodes + 0.6, "ro", markersize=3)

    ax.set_xlim(t_start, t_end)
    ax.set_ylim(0, num_nodes + 1.5)
    ax.set_yticks(range(0, num_nodes, 2))
    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Node ID", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    legend_handles = [
        mpatches.Patch(color=state_colors[-1], label="Idle"),
        mpatches.Patch(color=state_colors[-2], label="Switching Off"),
        mpatches.Patch(color=state_colors[-3], label="Switching On"),
        mpatches.Patch(color=state_colors[-4], label="Sleeping"),
        mpatches.Patch(color="#4C78A8", label="Computing (Jobs)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="red", markersize=6, label="Job Submission"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=3, fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)

    # 1. Tugas 1: HandsOn
    print("=== Running Tugas 1 (HandsOn) ===")
    handson_rows = []
    for t_min in TIMEOUTS_MIN:
        t_sec = t_min * 60
        out_dir = f"results/handson_{t_min}" if t_min == 5 else None
        res = run_single(
            "Tugas_HandsOn/workload.json",
            "Tugas_HandsOn/platform.json",
            "easy_auto",
            t_sec,
            out_dir=out_dir,
        )
        res["timeout_min"] = t_min
        handson_rows.append(res)
        print(f"  Timeout {t_min:2d} min: WastedEnergy={res['total_energy_waste']:.1f} J, AvgWait={res['avg_waiting_time']:.2f} s")

    df_h = pd.DataFrame(handson_rows)
    df_h.to_csv("outputs/tugas1_handson_metrics.csv", index=False)

    plot_bar_metric(
        [str(t) for t in TIMEOUTS_MIN],
        df_h["total_energy_waste"].tolist(),
        "Timeout Policy (minutes)",
        "Total Wasted Energy (MJ)",
        "Figure 12 (Dummy / HandsOn): Total Wasted Energy vs Timeout Policy",
        "outputs/Tugas1_Figure12_WastedEnergy.png",
        fmt="%.1f",
        scale_y=1e6,
    )
    plot_bar_metric(
        [str(t) for t in TIMEOUTS_MIN],
        df_h["avg_waiting_time"].tolist(),
        "Timeout Policy (minutes)",
        "Average Job Waiting Time (seconds)",
        "Figure 13 (Dummy / HandsOn): Average Job Waiting Time vs Timeout Policy",
        "outputs/Tugas1_Figure13_WaitingTime.png",
        fmt="%.1f",
    )

    # Gantt chart for timeout = 5 min (representative window)
    with open("Tugas_HandsOn/platform.json") as f:
        n_nodes = len(json.load(f)["machines"])
    df_nl = pd.read_csv("results/handson_5/node_log.csv")
    t_max = float(df_nl["finish_time"].max())
    # Use full range if small, or first 30% representative window if very long
    t_end = min(t_max, 15000.0) if t_max > 20000 else t_max
    plot_gantt_chart(
        "results/handson_5/node_log.csv",
        "outputs/Tugas1_GanttChart_5min.png",
        num_nodes=n_nodes,
        t_start=0,
        t_end=t_end,
        title=f"Gantt Chart — HandsOn Workload (EASY Auto, Timeout = 5 min, 0–{int(t_end)}s)",
    )
    print("Tugas 1 complete! Plots saved to outputs/")

    # 2. Tugas 2 Baseline: NASA-20%
    print("\n=== Running Tugas 2 Baseline (NASA-20%) ===")
    nasa20_rows = []
    for t_min in TIMEOUTS_MIN:
        t_sec = t_min * 60
        res = run_single(
            "Tugas_Project/nasa-20-back.json",
            "Tugas_Project/platform-nasa.json",
            "easy_auto",
            t_sec,
            out_dir=None,
        )
        res["timeout_min"] = t_min
        nasa20_rows.append(res)
        print(f"  Timeout {t_min:2d} min: WastedEnergy={res['total_energy_waste']:.1f} J, AvgWait={res['avg_waiting_time']:.2f} s")

    df_n20 = pd.DataFrame(nasa20_rows)
    df_n20.to_csv("outputs/tugas2_nasa20_baseline.csv", index=False)
    print("Tugas 2 NASA-20% baseline complete!")


if __name__ == "__main__":
    main()
