"""
plot_results.py
---------------
Generates all required figures:

1. figures/proto_training_curve.png    - ProtoNet loss + accuracy over episodes
2. figures/maml_training_curve.png     - MAML loss + accuracy over iterations
3. figures/maml_inner_loop_curve.png   - MAML steps 1-10 vs accuracy (Section B)
4. figures/proto_kshot_comparison.png  - ProtoNet 1-shot vs 5-shot (Section B)
5. figures/final_results_comparison.png - ProtoNet vs MAML final results (Section C)
"""

import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
LOGS = ROOT / "logs"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "lines.linewidth": 2,
})

PROTO_COLOR = "#2196F3"
MAML_COLOR  = "#F44336"


def smooth(values, window=50):
    """Moving average. Returns array of same length using 'valid' mode,
    so we also return the matching x indices."""
    if len(values) < window:
        return np.arange(len(values)), np.array(values)
    kernel  = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    # valid convolution trims (window-1) points from the start
    x_start = window - 1
    x = np.arange(x_start, x_start + len(smoothed))
    return x, smoothed


# ── Figure 1: ProtoNet training curve ────────────────────────────────────────

def plot_proto_training():
    csv_path = LOGS / "proto_train_log.csv"
    if not csv_path.exists():
        print(f"  Skipping proto training curve (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    xi, yi = smooth(df["train_loss"].values)
    ax1.plot(df["episode"].values[xi], yi, color=PROTO_COLOR, label="Train Loss (smoothed)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("ProtoNet -- Training Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    xi2, yi2 = smooth(df["train_acc"].values)
    ax2.plot(df["episode"].values[xi2], yi2, color=PROTO_COLOR, label="Train Acc (smoothed)")

    val_df = df[df["val_acc"] > 0]
    if not val_df.empty:
        ax2.errorbar(val_df["episode"], val_df["val_acc"],
                     yerr=val_df["val_ci"] * 1.96,
                     fmt="o", color="navy", label="Val Acc +/- CI",
                     capsize=4, markersize=5)

    ax2.set_xlabel("Episode"); ax2.set_ylabel("Accuracy")
    ax2.set_title("ProtoNet -- Training Accuracy")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = FIGS / "proto_training_curve.png"
    plt.savefig(out); plt.close()
    print(f"  Saved: {out}")


# ── Figure 2: MAML training curve ────────────────────────────────────────────

def plot_maml_training():
    csv_path = LOGS / "maml_train_log.csv"
    if not csv_path.exists():
        print(f"  Skipping MAML training curve (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    xi, yi = smooth(df["meta_loss"].values)
    ax1.plot(df["iteration"].values[xi], yi, color=MAML_COLOR, label="Meta Loss (smoothed)")
    ax1.set_xlabel("Iteration"); ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("MAML -- Meta-Training Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    xi2, yi2 = smooth(df["meta_acc"].values)
    ax2.plot(df["iteration"].values[xi2], yi2, color=MAML_COLOR, label="Meta Acc (smoothed)")

    val_df = df[df["val_acc"] > 0]
    if not val_df.empty:
        ax2.errorbar(val_df["iteration"], val_df["val_acc"],
                     yerr=val_df["val_ci"] * 1.96,
                     fmt="s", color="darkred", label="Val Acc +/- CI",
                     capsize=4, markersize=5)

    ax2.set_xlabel("Iteration"); ax2.set_ylabel("Accuracy")
    ax2.set_title("MAML -- Meta-Training Accuracy")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = FIGS / "maml_training_curve.png"
    plt.savefig(out); plt.close()
    print(f"  Saved: {out}")


# ── Figure 3: MAML inner-loop convergence curve ───────────────────────────────

def plot_inner_loop_curve():
    csv_path = LOGS / "maml_inner_loop_curve.csv"
    if not csv_path.exists():
        print(f"  Skipping inner-loop curve (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(df["inner_steps"], df["mean_acc"] * 100,
                yerr=df["ci"] * 100 * 1.96,
                fmt="o-", color=MAML_COLOR, capsize=5,
                label="Query Accuracy +/- 95% CI")

    ax.axhline(y=20, color="gray", linestyle="--", alpha=0.6,
               label="Random baseline (5-way = 20%)")

    # Annotate each point
    for _, row in df.iterrows():
        ax.annotate(f"{row['mean_acc']*100:.1f}%",
                    xy=(row["inner_steps"], row["mean_acc"] * 100),
                    xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9)

    ax.set_xlabel("Number of Inner Gradient Steps")
    ax.set_ylabel("Query Set Accuracy (%)")
    ax.set_title("MAML -- Inner Loop Convergence\n(5-way 1-shot, Ge'ez evaluation split, 600 episodes)")
    ax.set_xticks(df["inner_steps"])
    ax.set_ylim(0, 80)
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = FIGS / "maml_inner_loop_curve.png"
    plt.savefig(out); plt.close()
    print(f"  Saved: {out}")


# ── Figure 4: ProtoNet 1-shot vs 5-shot ──────────────────────────────────────

def plot_proto_kshot():
    csv_path = LOGS / "eval_results.csv"
    if not csv_path.exists():
        print(f"  Skipping k-shot comparison (not found: {csv_path})")
        return

    df     = pd.read_csv(csv_path)
    # Keep only unique rows for ProtoNet
    proto  = df[df["system"] == "ProtoNet"].drop_duplicates(subset=["setting"])
    if proto.empty:
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    settings = proto["setting"].tolist()
    means    = proto["mean_acc"].astype(float).values * 100
    cis      = proto["ci"].astype(float).values * 100 * 1.96
    colors   = [PROTO_COLOR, "#1565C0"]

    bars = ax.bar(settings, means, yerr=cis, color=colors,
                  capsize=8, width=0.4, edgecolor="black")

    for bar, m, ci in zip(bars, means, cis):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ci + 0.5,
                f"{m:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.axhline(y=20, color="gray", linestyle="--", alpha=0.6, label="Random baseline (20%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ProtoNet -- 1-shot vs 5-shot\n(5-way, Ge'ez evaluation split, 600 episodes)")
    ax.set_ylim(0, 105)
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = FIGS / "proto_kshot_comparison.png"
    plt.savefig(out); plt.close()
    print(f"  Saved: {out}")


# ── Figure 5: Final comparison bar chart ─────────────────────────────────────

def plot_final_comparison():
    csv_path = LOGS / "eval_results.csv"
    if not csv_path.exists():
        print(f"  Skipping final comparison (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path).drop_duplicates(subset=["system", "setting"])

    fig, ax = plt.subplots(figsize=(10, 6))
    settings = ["5-way 1-shot", "5-way 5-shot"]
    x        = np.arange(len(settings))
    width    = 0.35

    for i, (system, color) in enumerate([("ProtoNet", PROTO_COLOR),
                                          ("MAML",     MAML_COLOR)]):
        sys_df = df[df["system"] == system]
        if sys_df.empty:
            continue
        means = sys_df["mean_acc"].astype(float).values * 100
        cis   = sys_df["ci"].astype(float).values * 100 * 1.96

        offset = (i - 0.5) * width
        bars   = ax.bar(x + offset, means, width, yerr=cis,
                        capsize=6, color=color, label=system,
                        edgecolor="black", alpha=0.85)

        for bar, m, ci in zip(bars, means, cis):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + ci + 0.5,
                    f"{m:.1f}%", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    ax.axhline(y=20, color="gray", linestyle="--", alpha=0.6,
               label="Random baseline (20%)")
    ax.set_xticks(x)
    ax.set_xticklabels(settings)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ProtoNet vs MAML -- 5-way Few-Shot on Ge'ez Script\n"
                 "(600 episodes, Omniglot evaluation split)")
    ax.set_ylim(0, 110)
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = FIGS / "final_results_comparison.png"
    plt.savefig(out); plt.close()
    print(f"  Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Generating All Figures")
    print("=" * 60)
    plot_proto_training()
    plot_maml_training()
    plot_inner_loop_curve()
    plot_proto_kshot()
    plot_final_comparison()
    print("\nAll figures saved to:", FIGS)


if __name__ == "__main__":
    main()
