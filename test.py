"""
test.py
-------
Quick sanity-check: verifies that all components work correctly
WITHOUT requiring the full Omniglot dataset.

Tests:
  1. Backbone forward pass (shape check)
  2. ProtoNet episode forward pass (loss + accuracy)
  3. MAML inner loop (adapted model produces lower support loss)
  4. Metrics (confidence interval)
  5. Gradient flow through ProtoNet

Run this before starting full training to catch any import or shape errors.
"""

import sys
import os
import random
from pathlib import Path

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.backbone import get_backbone
from systems.proto_net import (PrototypicalNetwork, proto_episode_loss,
                                proto_episode_accuracy)
from systems.maml import MAMLClassifier, inner_loop, maml_episode_loss
from utils.metrics import mean_confidence_interval, format_result

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")


# ── Synthetic episode generator ───────────────────────────────────────────────

def make_episode(n_way=5, k_shot=1, q_query=15, img_size=28):
    """Create a random synthetic episode for testing."""
    n_support = n_way * k_shot
    n_query = n_way * q_query

    sup_img = torch.randn(n_support, 1, img_size, img_size)
    sup_lbl = torch.arange(n_way).repeat_interleave(k_shot)
    qry_img = torch.randn(n_query, 1, img_size, img_size)
    qry_lbl = torch.arange(n_way).repeat_interleave(q_query)

    return (sup_img.to(DEVICE), sup_lbl.to(DEVICE),
            qry_img.to(DEVICE), qry_lbl.to(DEVICE))


# ── Test 1: Backbone ──────────────────────────────────────────────────────────

def test_backbone():
    print("Test 1: Backbone forward pass ...")
    backbone = get_backbone().to(DEVICE)
    x = torch.randn(10, 1, 28, 28).to(DEVICE)
    out = backbone(x)
    assert out.shape == (10, 64), f"Expected (10, 64), got {out.shape}"
    print(f"  Input: {x.shape}  ->  Output: {out.shape}  [OK]")


# ── Test 2: ProtoNet ──────────────────────────────────────────────────────────

def test_proto_net():
    print("\nTest 2: ProtoNet episode forward pass ...")
    N_WAY, K_SHOT, Q_QUERY = 5, 1, 15

    backbone = get_backbone().to(DEVICE)
    model = PrototypicalNetwork(backbone).to(DEVICE)

    sup_img, sup_lbl, qry_img, qry_lbl = make_episode(N_WAY, K_SHOT, Q_QUERY)

    log_probs, prototypes = model(sup_img, sup_lbl, qry_img, N_WAY)

    assert log_probs.shape == (N_WAY * Q_QUERY, N_WAY), \
        f"log_probs shape: {log_probs.shape}"
    assert prototypes.shape == (N_WAY, 64), \
        f"prototypes shape: {prototypes.shape}"

    loss = proto_episode_loss(log_probs, qry_lbl)
    acc = proto_episode_accuracy(log_probs, qry_lbl)

    assert loss.item() > 0, "Loss should be positive"
    assert 0.0 <= acc <= 1.0, f"Accuracy out of range: {acc}"

    print(f"  log_probs: {log_probs.shape}  prototypes: {prototypes.shape}")
    print(f"  Loss: {loss.item():.4f}  Accuracy: {acc:.3f}  [OK]")
    print(f"  (Random baseline for 5-way = 0.200, got {acc:.3f} -- expected ~0.2)")


# ── Test 3: MAML inner loop ───────────────────────────────────────────────────

def test_maml():
    print("\nTest 3: MAML inner loop ...")
    N_WAY, K_SHOT, Q_QUERY = 5, 1, 15

    backbone = get_backbone().to(DEVICE)
    model = MAMLClassifier(backbone, n_way=N_WAY).to(DEVICE)

    sup_img, sup_lbl, qry_img, qry_lbl = make_episode(N_WAY, K_SHOT, Q_QUERY)

    # Compute support loss BEFORE adaptation
    model.eval()
    with torch.no_grad():
        logits_before = model(sup_img)
        loss_before = nn.functional.cross_entropy(logits_before, sup_lbl).item()

    # Adapt
    adapted = inner_loop(model, sup_img, sup_lbl,
                         inner_lr=0.4, inner_steps=5, first_order=True)

    # Compute support loss AFTER adaptation
    adapted.eval()
    with torch.no_grad():
        logits_after = adapted(sup_img)
        loss_after = nn.functional.cross_entropy(logits_after, sup_lbl).item()

    print(f"  Support loss before adaptation: {loss_before:.4f}")
    print(f"  Support loss after  adaptation: {loss_after:.4f}")
    assert loss_after < loss_before, \
        "Inner loop should reduce support loss!"
    print(f"  Loss decreased by {loss_before - loss_after:.4f}  [OK]")

    _, acc = maml_episode_loss(adapted, qry_img, qry_lbl)
    print(f"  Query accuracy (random init): {acc:.3f}")


# ── Test 4: Metrics ───────────────────────────────────────────────────────────

def test_metrics():
    print("\nTest 4: Confidence interval ...")
    accs = [random.uniform(0.7, 0.9) for _ in range(600)]
    mean, ci = mean_confidence_interval(accs)
    result_str = format_result(mean, ci)
    print(f"  600 random accuracies -> {result_str}  [OK]")
    assert 0 < ci < 0.05, f"CI seems too large: {ci}"


# ── Test 5: Gradient flow ─────────────────────────────────────────────────────

def test_gradient_flow():
    print("\nTest 5: Gradient flow through ProtoNet ...")
    N_WAY, K_SHOT, Q_QUERY = 5, 5, 15

    backbone = get_backbone().to(DEVICE)
    model = PrototypicalNetwork(backbone).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    sup_img, sup_lbl, qry_img, qry_lbl = make_episode(N_WAY, K_SHOT, Q_QUERY)

    optimizer.zero_grad()
    log_probs, _ = model(sup_img, sup_lbl, qry_img, N_WAY)
    loss = proto_episode_loss(log_probs, qry_lbl)
    loss.backward()

    has_grad = all(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.parameters() if p.requires_grad
    )
    assert has_grad, "Some parameters have no gradient!"
    optimizer.step()
    print(f"  Loss: {loss.item():.4f}  Gradients: OK  [OK]")


# ── Run all tests ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Sanity Check -- All Components")
    print("=" * 60)

    try:
        test_backbone()
        test_proto_net()
        test_maml()
        test_metrics()
        test_gradient_flow()
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
        print("\nNext steps:")
        print("  1. python data/download_data.py   <- download Omniglot")
        print("  2. python train_proto.py           <- train ProtoNet")
        print("  3. python train_maml.py            <- train MAML")
        print("  4. python evaluate.py              <- evaluate both")
        print("  5. python plot_results.py          <- generate figures")
    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
