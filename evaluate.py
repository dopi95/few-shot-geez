"""
evaluate.py
-----------
Evaluates BOTH systems on the Ge'ez / Omniglot evaluation split.

Evaluation protocol (standard few-shot benchmark)
--------------------------------------------------
- 600 randomly sampled episodes
- 5-way, 1-shot  AND  5-way, 5-shot
- Report: mean accuracy +/- 95% confidence interval

For MAML, also sweeps inner loop steps 1-10 to produce the
convergence curve (Section B of the write-up).

Outputs
-------
  logs/eval_results.csv          final results table
  logs/maml_inner_loop_curve.csv inner-loop step vs accuracy
"""

import csv
import sys
import random
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.backbone import get_backbone
from systems.proto_net import PrototypicalNetwork, proto_episode_accuracy
from systems.maml import MAMLClassifier, inner_loop, maml_episode_loss
from utils.episode_sampler import get_split_sampler
from utils.metrics import mean_confidence_interval, format_result

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

N_WAY      = 5
Q_QUERY    = 15
N_EPISODES = 600
INNER_LR   = 0.4
INNER_STEPS_EVAL = 5

EVAL_SPLIT      = ROOT / "data" / "omniglot" / "images_evaluation"
PROTO_CKPT      = ROOT / "logs" / "proto_best.pt"
MAML_CKPT       = ROOT / "logs" / "maml_best.pt"
RESULTS_CSV     = ROOT / "logs" / "eval_results.csv"
INNER_CURVE_CSV = ROOT / "logs" / "maml_inner_loop_curve.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── ProtoNet evaluation ───────────────────────────────────────────────────────

def eval_proto(k_shot: int) -> tuple:
    print(f"\n[ProtoNet] 5-way {k_shot}-shot evaluation on Ge'ez split ...")
    sampler  = get_split_sampler(str(EVAL_SPLIT), N_WAY, k_shot, Q_QUERY)
    backbone = get_backbone().to(DEVICE)
    model    = PrototypicalNetwork(backbone).to(DEVICE)

    if PROTO_CKPT.exists():
        model.load_state_dict(torch.load(PROTO_CKPT, map_location=DEVICE))
        print(f"  Loaded checkpoint: {PROTO_CKPT}")
    else:
        print("  WARNING: No checkpoint found -- using random weights.")

    model.eval()
    accs = []
    with torch.no_grad():
        for ep in range(N_EPISODES):
            sup_img, sup_lbl, qry_img, qry_lbl = sampler.sample_episode(DEVICE)
            log_probs, _ = model(sup_img, sup_lbl, qry_img, N_WAY)
            accs.append(proto_episode_accuracy(log_probs, qry_lbl))
            if (ep + 1) % 100 == 0:
                m, ci = mean_confidence_interval(accs)
                print(f"  Episode {ep+1:>4}/{N_EPISODES}  running: {format_result(m, ci)}")

    mean, ci = mean_confidence_interval(accs)
    print(f"  FINAL: {format_result(mean, ci)}")
    return mean, ci


# ── MAML evaluation ───────────────────────────────────────────────────────────

def eval_maml(k_shot: int, inner_steps: int = INNER_STEPS_EVAL) -> tuple:
    print(f"\n[MAML] 5-way {k_shot}-shot evaluation (inner_steps={inner_steps}) on Ge'ez split ...")
    sampler  = get_split_sampler(str(EVAL_SPLIT), N_WAY, k_shot, Q_QUERY)
    backbone = get_backbone().to(DEVICE)
    model    = MAMLClassifier(backbone, n_way=N_WAY).to(DEVICE)

    if MAML_CKPT.exists():
        model.load_state_dict(torch.load(MAML_CKPT, map_location=DEVICE))
        print(f"  Loaded checkpoint: {MAML_CKPT}")
    else:
        print("  WARNING: No checkpoint found -- using random weights.")

    accs = []
    for ep in range(N_EPISODES):
        sup_img, sup_lbl, qry_img, qry_lbl = sampler.sample_episode(DEVICE)
        nn.init.xavier_uniform_(model.head.weight)
        nn.init.zeros_(model.head.bias)
        adapted = inner_loop(model, sup_img, sup_lbl, INNER_LR, inner_steps, True)
        _, acc  = maml_episode_loss(adapted, qry_img, qry_lbl)
        accs.append(acc)
        if (ep + 1) % 100 == 0:
            m, ci = mean_confidence_interval(accs)
            print(f"  Episode {ep+1:>4}/{N_EPISODES}  running: {format_result(m, ci)}")

    mean, ci = mean_confidence_interval(accs)
    print(f"  FINAL: {format_result(mean, ci)}")
    return mean, ci


# ── MAML inner-loop convergence curve ────────────────────────────────────────

def maml_inner_loop_curve(k_shot: int = 1) -> None:
    print(f"\n[MAML] Inner-loop convergence curve (5-way {k_shot}-shot, steps 1-10) ...")
    sampler  = get_split_sampler(str(EVAL_SPLIT), N_WAY, k_shot, Q_QUERY)
    backbone = get_backbone().to(DEVICE)
    model    = MAMLClassifier(backbone, n_way=N_WAY).to(DEVICE)

    if MAML_CKPT.exists():
        model.load_state_dict(torch.load(MAML_CKPT, map_location=DEVICE))

    rows = []
    for steps in range(1, 11):
        accs = []
        for _ in range(N_EPISODES):
            sup_img, sup_lbl, qry_img, qry_lbl = sampler.sample_episode(DEVICE)
            nn.init.xavier_uniform_(model.head.weight)
            nn.init.zeros_(model.head.bias)
            adapted = inner_loop(model, sup_img, sup_lbl, INNER_LR, steps, True)
            _, acc  = maml_episode_loss(adapted, qry_img, qry_lbl)
            accs.append(acc)
        mean, ci = mean_confidence_interval(accs)
        print(f"  steps={steps:>2}  acc={format_result(mean, ci)}")
        rows.append([steps, f"{mean:.6f}", f"{ci:.6f}"])

    with open(INNER_CURVE_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inner_steps", "mean_acc", "ci"])
        writer.writerows(rows)
    print(f"  Saved: {INNER_CURVE_CSV}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Evaluation: Both Systems on Ge'ez / Omniglot Eval Split")
    print(f"  Device    : {DEVICE}")
    print(f"  Episodes  : {N_EPISODES}")
    print("=" * 60)

    if not EVAL_SPLIT.exists():
        print("ERROR: Run  python data/download_data.py  first.")
        sys.exit(1)

    results = []

    for k in [1, 5]:
        mean, ci = eval_proto(k_shot=k)
        results.append(["ProtoNet", f"5-way {k}-shot", f"{mean:.6f}", f"{ci:.6f}"])

    for k in [1, 5]:
        mean, ci = eval_maml(k_shot=k)
        results.append(["MAML", f"5-way {k}-shot", f"{mean:.6f}", f"{ci:.6f}"])

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "setting", "mean_acc", "ci"])
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'System':<12} {'Setting':<18} {'Accuracy'}")
    print("-" * 50)
    for row in results:
        print(f"{row[0]:<12} {row[1]:<18} {format_result(float(row[2]), float(row[3]))}")

    print(f"\nFull results saved to: {RESULTS_CSV}")

    maml_inner_loop_curve(k_shot=1)


if __name__ == "__main__":
    main()
