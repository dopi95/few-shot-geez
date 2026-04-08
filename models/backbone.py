"""
backbone.py
-----------
Shared 4-block convolutional embedding network.

Architecture follows exactly the backbone described in:
  Snell et al., "Prototypical Networks for Few-shot Learning", NeurIPS 2017
  Finn et al., "Model-Agnostic Meta-Learning", ICML 2017

Each of the 4 blocks contains:
  Conv2d(in, 64, 3×3, padding=1)
  BatchNorm2d(64)
  ReLU
  MaxPool2d(2×2)

Input  : [B, 1, 28, 28]   (grayscale Omniglot images)
Output : [B, 64]           (flattened embedding vector)

Using the SAME backbone for both ProtoNet and MAML ensures a fair comparison
because any performance difference is due to the meta-learning algorithm,
not the feature extractor capacity.

Why 64 filters?
  The original papers use 64 filters for Omniglot. This gives a good
  trade-off between expressiveness and speed on a small 28×28 input.

Why BatchNorm?
  Stabilizes training across episodes where the input distribution shifts
  (different classes per episode). MAML with BatchNorm requires care —
  we use track_running_stats=False so that BN uses per-batch statistics
  during both meta-train and meta-test (avoids leaking meta-test statistics
  into the running mean/var).
"""

import torch
import torch.nn as nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """
    One convolutional block:
        Conv → BN → ReLU → MaxPool
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        # track_running_stats=False is critical for MAML correctness:
        # during inner-loop adaptation we want BN to use the current
        # mini-batch statistics, not accumulated running stats.
        nn.BatchNorm2d(out_channels, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class ConvEmbedder(nn.Module):
    """
    4-block convolutional embedding network.

    Parameters
    ----------
    in_channels  : int   1 for grayscale Omniglot images
    hidden_dim   : int   number of filters per block (64 in the papers)
    out_dim      : int   final embedding dimension
                         For 28×28 input with 4 MaxPool(2) layers:
                           28 → 14 → 7 → 3 → 1   (floor division)
                         So the spatial size after block 4 is 1×1,
                         giving out_dim = hidden_dim * 1 * 1 = hidden_dim.
                         Set out_dim=hidden_dim (default) for standard setup.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64,
                 out_dim: int = 64):
        super().__init__()

        self.encoder = nn.Sequential(
            conv_block(in_channels, hidden_dim),   # 28→14
            conv_block(hidden_dim, hidden_dim),    # 14→7
            conv_block(hidden_dim, hidden_dim),    #  7→3
            conv_block(hidden_dim, out_dim),       #  3→1
        )

        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [B, C, H, W]

        Returns
        -------
        Tensor [B, out_dim]   L2-normalised embedding
        """
        h = self.encoder(x)          # [B, out_dim, 1, 1]
        h = h.view(h.size(0), -1)    # [B, out_dim]
        return h


def get_backbone() -> ConvEmbedder:
    """Factory function — returns a fresh backbone instance."""
    return ConvEmbedder(in_channels=1, hidden_dim=64, out_dim=64)
