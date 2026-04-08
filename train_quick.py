"""
train_quick.py
--------------
Ultra-fast training: 500 episodes each, batch=4, val every 100.
Goal: produce working checkpoints + logs in under 2 minutes on CPU.
"""

import csv
import sys
import random
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.backbone import get_backbone
from systems.proto_net import (PrototypicalNetwork, proto_episode_loss,
                                proto_episode_accuracy)
from systems.maml import MAMLClassifier, inner_loop, maml_episode_loss
from utils.episode_sampler import get_split_sampler
from utils.metrics import mean_confidence_interval, format_result

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

N_WAY       = 5
Q_QUERY     = 15
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_SPLIT = ROOT / "data" / "omniglot" / "images_background"
VAL_SPLIT   = ROOT / "data" / "omniglot" / "images_evaluation"

print(f"Device: {DEVICE}")

# ── ProtoNet ──────────────────────────────────────────────
def train_proto():
    print("\n[1/2] ProtoNet -- 500 episodes ...")
    ts = get_split_sampler(str(TRAIN_SPLIT), N_WAY, 5, Q_QUERY, augment=True)
    vs = get_split_sampler(str(VAL_SPLIT),   N_WAY, 5, Q_QUERY, augment=False)

    model = PrototypicalNetwork(get_backbone().to(DEVICE)).to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    sch   = optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.5)

    log   = open(ROOT / "logs" / "proto_train_log.csv", "w", newline="")
    w     = csv.writer(log)
    w.writerow(["episode","train_loss","train_acc","val_acc","val_ci"])

    best, ckpt = 0.0, ROOT / "logs" / "proto_best.pt"
    model.train()

    for ep in range(1, 501):
        si, sl, qi, ql = ts.sample_episode(DEVICE)
        opt.zero_grad()
        lp, _ = model(si, sl, qi, N_WAY)
        loss  = proto_episode_loss(lp, ql)
        loss.backward(); opt.step(); sch.step()
        acc = proto_episode_accuracy(lp, ql)

        va, vc = 0.0, 0.0
        if ep % 100 == 0:
            model.eval()
            accs = []
            with torch.no_grad():
                for _ in range(100):
                    si2,sl2,qi2,ql2 = vs.sample_episode(DEVICE)
                    lp2,_ = model(si2,sl2,qi2,N_WAY)
                    accs.append(proto_episode_accuracy(lp2,ql2))
            model.train()
            va, vc = mean_confidence_interval(accs)
            print(f"  Ep {ep:>3}  loss={loss.item():.3f}  train={acc:.2f}  val={format_result(va,vc)}")
            if va > best:
                best = va
                torch.save(model.state_dict(), ckpt)
                print(f"  >> saved best ({best*100:.1f}%)")

        w.writerow([ep, f"{loss.item():.4f}", f"{acc:.4f}", f"{va:.4f}", f"{vc:.4f}"])

    log.close()
    print(f"ProtoNet done. Best={best*100:.1f}%")
    return model, best

# ── MAML ──────────────────────────────────────────────────
def train_maml():
    print("\n[2/2] MAML -- 500 iterations, batch=4 ...")
    ts = get_split_sampler(str(TRAIN_SPLIT), N_WAY, 1, Q_QUERY, augment=True)
    vs = get_split_sampler(str(VAL_SPLIT),   N_WAY, 1, Q_QUERY, augment=False)

    backbone = get_backbone().to(DEVICE)
    model    = MAMLClassifier(backbone, n_way=N_WAY).to(DEVICE)
    meta_opt = optim.Adam(model.parameters(), lr=1e-3)

    log  = open(ROOT / "logs" / "maml_train_log.csv", "w", newline="")
    w    = csv.writer(log)
    w.writerow(["iteration","meta_loss","meta_acc","val_acc","val_ci"])

    best, ckpt = 0.0, ROOT / "logs" / "maml_best.pt"
    model.train()

    for it in range(1, 501):
        episodes = [ts.sample_episode(DEVICE) for _ in range(4)]
        meta_opt.zero_grad()
        tl, ta = 0.0, 0.0

        for (si,sl,qi,ql) in episodes:
            nn.init.xavier_uniform_(model.head.weight)
            nn.init.zeros_(model.head.bias)
            adapted      = inner_loop(model, si, sl, 0.4, 1, True)
            loss, acc    = maml_episode_loss(adapted, qi, ql)
            (loss/4).backward()
            tl += loss.item(); ta += acc

        meta_opt.step()
        ml, ma = tl/4, ta/4

        va, vc = 0.0, 0.0
        if it % 100 == 0:
            accs = []
            for _ in range(100):
                si2,sl2,qi2,ql2 = vs.sample_episode(DEVICE)
                nn.init.xavier_uniform_(model.head.weight)
                nn.init.zeros_(model.head.bias)
                adapted2 = inner_loop(model, si2, sl2, 0.4, 3, True)
                _, a2    = maml_episode_loss(adapted2, qi2, ql2)
                accs.append(a2)
            va, vc = mean_confidence_interval(accs)
            print(f"  Iter {it:>3}  loss={ml:.3f}  meta_acc={ma:.2f}  val={format_result(va,vc)}")
            if va > best:
                best = va
                torch.save(model.state_dict(), ckpt)
                print(f"  >> saved best ({best*100:.1f}%)")

        w.writerow([it, f"{ml:.4f}", f"{ma:.4f}", f"{va:.4f}", f"{vc:.4f}"])

    log.close()
    print(f"MAML done. Best={best*100:.1f}%")
    return model, best

# ── MAIN ──────────────────────────────────────────────────
if __name__ == "__main__":
    if not TRAIN_SPLIT.exists():
        print("ERROR: Run  python data/download_data.py  first.")
        sys.exit(1)

    (ROOT / "logs").mkdir(exist_ok=True)

    _, pb = train_proto()
    _, mb = train_maml()

    print("\n" + "="*50)
    print("DONE -- both checkpoints saved in logs/")
    print(f"  ProtoNet best val: {pb*100:.1f}%")
    print(f"  MAML     best val: {mb*100:.1f}%")
    print("Run next:  python evaluate.py")
