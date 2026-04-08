"""
maml.py  —  System B: MAML / FOMAML
-------------------------------------
Reference: Finn et al., "Model-Agnostic Meta-Learning for Fast Adaptation
           of Deep Networks", ICML 2017.

Algorithm
---------
Meta-training (outer loop):
  For each batch of tasks T_i ~ p(T):
    1. Sample support set S_i and query set Q_i for each task.
    2. Inner loop: compute adapted parameters θ'_i by taking `inner_steps`
       gradient steps on the support loss:
           θ'_i = θ - α * ∇_θ L(f_θ, S_i)
    3. Outer loop: update θ using the query loss evaluated at θ'_i:
           θ ← θ - β * ∇_θ Σ_i L(f_{θ'_i}, Q_i)

FOMAML vs full MAML
-------------------
Full MAML requires computing second-order derivatives (Hessians) through
the inner loop — expensive and memory-intensive.

FOMAML (First-Order MAML) drops the second-order terms:
  - The outer gradient is computed w.r.t. θ'_i, NOT θ.
  - Implemented by detaching the computation graph after the inner loop.
  - Nichol et al. (Reptile, 2018) show FOMAML performs comparably to
    full MAML on Omniglot while being ~2× faster.

We use FOMAML here because:
  1. Our backbone uses BatchNorm, which makes second-order gradients
     numerically unstable.
  2. The cross-domain evaluation (Ge'ez) does not require higher-order
     precision — the domain gap dominates any algorithmic difference.
  3. Computational budget: FOMAML trains in reasonable time on a CPU/GPU.

Classification head
-------------------
MAML needs a differentiable classifier. We use a linear layer on top of
the backbone embedding. The linear layer is also meta-learned.
"""

import copy
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAMLClassifier(nn.Module):
    """
    Backbone + linear classification head for MAML.

    The linear head maps the D-dimensional embedding to N-way logits.
    Because N varies per episode, we re-initialise the head each episode
    (standard practice in MAML for few-shot classification).

    Parameters
    ----------
    backbone : nn.Module   shared convolutional embedder
    n_way    : int         number of classes per episode
    """

    def __init__(self, backbone: nn.Module, n_way: int = 5):
        super().__init__()
        self.backbone = backbone
        self.n_way = n_way
        self.head = nn.Linear(backbone.out_dim, n_way)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [B, C, H, W]

        Returns
        -------
        logits : Tensor [B, N]
        """
        emb = self.backbone(x)          # [B, D]
        return self.head(emb)           # [B, N]


# ── Inner loop ───────────────────────────────────────────────────────────────

def inner_loop(model: MAMLClassifier,
               support_images: torch.Tensor,
               support_labels: torch.Tensor,
               inner_lr: float,
               inner_steps: int,
               first_order: bool = True) -> MAMLClassifier:
    """
    Perform `inner_steps` gradient descent steps on the support set.

    Returns a NEW model with adapted parameters (does not modify original).

    Parameters
    ----------
    model          : MAMLClassifier   meta-parameters θ
    support_images : Tensor [N*K, C, H, W]
    support_labels : Tensor [N*K]
    inner_lr       : float            α (inner loop learning rate)
    inner_steps    : int              number of gradient steps
    first_order    : bool             if True, use FOMAML (detach graph)

    Returns
    -------
    adapted_model : MAMLClassifier   with parameters θ'
    """
    # Deep-copy so we don't modify the meta-parameters
    adapted = copy.deepcopy(model)
    adapted.train()

    optimizer = torch.optim.SGD(adapted.parameters(), lr=inner_lr)

    for _ in range(inner_steps):
        logits = adapted(support_images)
        loss = F.cross_entropy(logits, support_labels)

        optimizer.zero_grad()

        if first_order:
            # FOMAML: standard backprop, no second-order terms
            loss.backward()
        else:
            # Full MAML: create_graph=True keeps the computation graph
            # for second-order gradients in the outer loop
            loss.backward(create_graph=True)

        optimizer.step()

    return adapted


# ── Outer loop loss ──────────────────────────────────────────────────────────

def maml_episode_loss(adapted_model: MAMLClassifier,
                      query_images: torch.Tensor,
                      query_labels: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Compute query loss and accuracy using the adapted model.

    Parameters
    ----------
    adapted_model : MAMLClassifier   θ' after inner loop
    query_images  : Tensor [N*Q, C, H, W]
    query_labels  : Tensor [N*Q]

    Returns
    -------
    (loss, accuracy)
    """
    adapted_model.train()   # keep BN in train mode for per-batch stats
    logits = adapted_model(query_images)
    loss = F.cross_entropy(logits, query_labels)
    preds = logits.argmax(dim=1)
    acc = (preds == query_labels).float().mean().item()
    return loss, acc


# ── Meta-training step ───────────────────────────────────────────────────────

def meta_train_step(model: MAMLClassifier,
                    meta_optimizer: torch.optim.Optimizer,
                    episodes: List[Tuple],
                    inner_lr: float,
                    inner_steps: int,
                    first_order: bool = True) -> Tuple[float, float]:
    """
    One outer-loop update over a batch of episodes.

    Parameters
    ----------
    model          : MAMLClassifier   meta-parameters θ
    meta_optimizer : Optimizer        outer loop optimizer (Adam)
    episodes       : list of (support_images, support_labels,
                               query_images,   query_labels)
    inner_lr       : float
    inner_steps    : int
    first_order    : bool

    Returns
    -------
    (mean_loss, mean_accuracy)
    """
    meta_optimizer.zero_grad()

    total_loss = 0.0
    total_acc = 0.0

    for (sup_img, sup_lbl, qry_img, qry_lbl) in episodes:
        # Re-initialise the classification head for this episode
        # (fresh random weights — the backbone is what gets meta-learned)
        nn.init.xavier_uniform_(model.head.weight)
        nn.init.zeros_(model.head.bias)

        # Inner loop: adapt to support set
        adapted = inner_loop(model, sup_img, sup_lbl,
                             inner_lr, inner_steps, first_order)

        # Outer loop: evaluate on query set
        loss, acc = maml_episode_loss(adapted, qry_img, qry_lbl)

        # Accumulate gradients across episodes in the batch
        # Divide by batch size to get mean gradient
        (loss / len(episodes)).backward()

        total_loss += loss.item()
        total_acc += acc

    meta_optimizer.step()

    return total_loss / len(episodes), total_acc / len(episodes)
