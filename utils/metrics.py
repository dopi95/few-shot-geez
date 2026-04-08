"""
metrics.py
----------
Accuracy computation and 95% confidence interval calculation.

The 95% CI formula used here is the standard one for a mean of Bernoulli
trials (episode-level accuracy treated as a single Bernoulli outcome):

    CI = 1.96 * std(accuracies) / sqrt(n_episodes)

This matches the evaluation protocol in Snell et al. (ProtoNets) and
Finn et al. (MAML).
"""

import numpy as np
import torch


def episode_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute accuracy for a single episode.

    Parameters
    ----------
    predictions : Tensor [N*Q]   predicted class indices (0 … N-1)
    labels      : Tensor [N*Q]   ground-truth class indices

    Returns
    -------
    float  accuracy in [0, 1]
    """
    correct = (predictions == labels).sum().item()
    return correct / len(labels)


def mean_confidence_interval(accuracies: list, confidence: float = 0.95) -> tuple:
    """
    Compute mean accuracy and 95% confidence interval over many episodes.

    Parameters
    ----------
    accuracies : list of float   one accuracy value per episode
    confidence : float           default 0.95

    Returns
    -------
    (mean, ci_half_width)
        Report as:  mean ± ci_half_width
    """
    n = len(accuracies)
    mean = np.mean(accuracies)
    std = np.std(accuracies, ddof=1)          # sample std

    # z-score for the given confidence level
    from scipy import stats
    z = stats.norm.ppf((1 + confidence) / 2)  # 1.96 for 95%
    ci = z * std / np.sqrt(n)

    return float(mean), float(ci)


def format_result(mean: float, ci: float) -> str:
    """Pretty-print a result as  'XX.XX% ± Y.YY%'."""
    return f"{mean * 100:.2f}% ± {ci * 100:.2f}%"
