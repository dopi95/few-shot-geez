"""
proto_net.py  —  System A: Prototypical Networks
-------------------------------------------------
Reference: Snell et al., "Prototypical Networks for Few-shot Learning",
           NeurIPS 2017.

Algorithm (one episode)
-----------------------
1. Embed all support images:  z_s = f_θ(x_s)   shape [N*K, D]
2. Compute class prototypes:  c_n = mean of z_s for class n   shape [N, D]
3. Embed all query images:    z_q = f_θ(x_q)   shape [N*Q, D]
4. Compute squared Euclidean distance from each query to each prototype:
       d(z_q_i, c_n) = ||z_q_i - c_n||²
5. Classify by nearest prototype:
       p(y=n | x_q_i) = softmax(-d(z_q_i, c_n))
6. Loss = cross-entropy over query predictions.

Why Euclidean distance?
  Snell et al. show that Euclidean distance outperforms cosine similarity
  for Prototypical Networks because the prototype (class mean) is the
  optimal Bregman representative under squared Euclidean distance.

Cross-domain transfer (Ge'ez)
  At evaluation time we simply replace the support set with Ge'ez images.
  No gradient update is needed — the prototype is computed analytically.
  This is the key advantage of metric-based methods for cross-domain transfer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalNetwork(nn.Module):
    """
    Wraps the backbone embedder with the prototypical classification head.

    Parameters
    ----------
    backbone : nn.Module   any embedding network f_θ: image → vector
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    # ── Core computation ────────────────────────────────────────────────────

    def compute_prototypes(self, support_images: torch.Tensor,
                           support_labels: torch.Tensor,
                           n_way: int) -> torch.Tensor:
        """
        Compute one prototype per class by averaging support embeddings.

        Parameters
        ----------
        support_images : Tensor [N*K, C, H, W]
        support_labels : Tensor [N*K]   values in {0, …, N-1}
        n_way          : int

        Returns
        -------
        prototypes : Tensor [N, D]
        """
        embeddings = self.backbone(support_images)   # [N*K, D]
        D = embeddings.size(1)
        prototypes = torch.zeros(n_way, D, device=embeddings.device)

        for cls in range(n_way):
            mask = (support_labels == cls)
            prototypes[cls] = embeddings[mask].mean(dim=0)

        return prototypes   # [N, D]

    def classify_queries(self, query_images: torch.Tensor,
                         prototypes: torch.Tensor) -> torch.Tensor:
        """
        Compute log-softmax scores for each query against each prototype.

        Distance metric: negative squared Euclidean distance.
        Softmax over negated distances → probability of each class.

        Parameters
        ----------
        query_images : Tensor [N*Q, C, H, W]
        prototypes   : Tensor [N, D]

        Returns
        -------
        log_probs : Tensor [N*Q, N]   log-probabilities over classes
        """
        query_emb = self.backbone(query_images)   # [N*Q, D]

        # Squared Euclidean distance: ||q - p||² = ||q||² + ||p||² - 2 q·p
        # Shape: [N*Q, N]
        dists = torch.cdist(query_emb, prototypes, p=2).pow(2)

        log_probs = F.log_softmax(-dists, dim=1)   # [N*Q, N]
        return log_probs

    def forward(self, support_images: torch.Tensor,
                support_labels: torch.Tensor,
                query_images: torch.Tensor,
                n_way: int):
        """
        Full episode forward pass.

        Returns
        -------
        log_probs : Tensor [N*Q, N]
        prototypes: Tensor [N, D]
        """
        prototypes = self.compute_prototypes(support_images, support_labels, n_way)
        log_probs = self.classify_queries(query_images, prototypes)
        return log_probs, prototypes


# ── Episode loss ─────────────────────────────────────────────────────────────

def proto_episode_loss(log_probs: torch.Tensor,
                       query_labels: torch.Tensor) -> torch.Tensor:
    """
    Cross-entropy loss for one episode.

    Parameters
    ----------
    log_probs    : Tensor [N*Q, N]   from classify_queries
    query_labels : Tensor [N*Q]      ground-truth episode-local labels

    Returns
    -------
    loss : scalar Tensor
    """
    return F.nll_loss(log_probs, query_labels)


def proto_episode_accuracy(log_probs: torch.Tensor,
                           query_labels: torch.Tensor) -> float:
    """Accuracy for one episode."""
    preds = log_probs.argmax(dim=1)
    return (preds == query_labels).float().mean().item()
