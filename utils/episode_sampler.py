"""
episode_sampler.py
------------------
Provides the OmniglotDataset and EpisodeSampler classes used by BOTH
Prototypical Networks and MAML.

Key concepts
------------
Episode  : One meta-learning "task".
           - N classes are randomly chosen from the alphabet pool.
           - For each class, K images  -> support set  (for adaptation / prototype)
           - For each class, Q images  -> query set    (for evaluation)

Support set : what the model "sees" at test time to learn from.
Query set   : what the model is evaluated on -- never seen during adaptation.

This file is intentionally dataset-agnostic: pass any root directory that
follows the Omniglot folder layout:
    root/
      alphabet_name/
        character_class_XX/
          image_01.png
          image_02.png
          ...
"""

import sys
import random
from pathlib import Path
from typing import List, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# Default image transform (matches original ProtoNet / MAML papers)
# Omniglot images are 105x105 grayscale.
# We resize to 28x28 (standard for Omniglot benchmarks) and invert so that
# strokes are white on black background.
DEFAULT_TRANSFORM = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),                        # [0,1] float
    transforms.Lambda(lambda x: 1.0 - x),        # invert: strokes -> white
    transforms.Normalize(mean=[0.5], std=[0.5]),  # -> [-1, 1]
])


class OmniglotDataset(Dataset):
    """
    Flat dataset: each item is (image_tensor, class_index).

    Parameters
    ----------
    root : str | Path
        Path to a split directory, e.g. data/omniglot/images_background
    transform : callable, optional
        Image transform pipeline.
    augment_rotations : bool
        If True, augment the class set by adding 90/180/270 degree rotations of
        every character (standard Omniglot augmentation -- quadruples classes).
    """

    def __init__(self, root, transform=None, augment_rotations: bool = False):
        self.root = Path(root)
        self.transform = transform or DEFAULT_TRANSFORM
        self.augment_rotations = augment_rotations
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_idx: dict = {}
        self._load_classes()

    def _load_classes(self):
        class_idx = 0
        rotations = [0, 90, 180, 270] if self.augment_rotations else [0]

        for alphabet_dir in sorted(self.root.iterdir()):
            if not alphabet_dir.is_dir():
                continue
            for char_dir in sorted(alphabet_dir.iterdir()):
                if not char_dir.is_dir():
                    continue
                images = sorted(char_dir.glob("*.png"))
                if not images:
                    images = sorted(char_dir.glob("*.jpg"))
                if not images:
                    continue

                for rot in rotations:
                    key = f"{char_dir}__rot{rot}"
                    self.class_to_idx[key] = class_idx
                    for img_path in images:
                        self.samples.append((img_path, class_idx, rot))
                    class_idx += 1

        self.num_classes = class_idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, rotation = self.samples[idx]
        img = Image.open(img_path).convert("L")
        if rotation != 0:
            img = img.rotate(rotation)
        if self.transform:
            img = self.transform(img)
        return img, label


class EpisodeSampler:
    """
    Samples N-way K-shot episodes from an OmniglotDataset.

    Each call to sample_episode() returns:
        support_images : Tensor [N*K, C, H, W]
        support_labels : Tensor [N*K]          (0 to N-1, episode-local)
        query_images   : Tensor [N*Q, C, H, W]
        query_labels   : Tensor [N*Q]          (0 to N-1, episode-local)

    Parameters
    ----------
    dataset : OmniglotDataset
    n_way   : int   Number of classes per episode (default 5)
    k_shot  : int   Support examples per class    (default 1)
    q_query : int   Query examples per class      (default 15)
    """

    def __init__(self, dataset: OmniglotDataset, n_way: int = 5,
                 k_shot: int = 1, q_query: int = 15):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query

        self.class_to_samples: dict = {}
        for idx, (_, label, _) in enumerate(dataset.samples):
            self.class_to_samples.setdefault(label, []).append(idx)

        self.all_classes = list(self.class_to_samples.keys())

    def sample_episode(self, device=None):
        """Returns a single episode as tensors."""
        episode_classes = random.sample(self.all_classes, self.n_way)

        support_imgs, support_lbls = [], []
        query_imgs, query_lbls = [], []

        for local_label, cls in enumerate(episode_classes):
            indices = self.class_to_samples[cls]
            chosen = random.sample(indices, self.k_shot + self.q_query)
            support_indices = chosen[:self.k_shot]
            query_indices   = chosen[self.k_shot:]

            for i in support_indices:
                img, _ = self.dataset[i]
                support_imgs.append(img)
                support_lbls.append(local_label)

            for i in query_indices:
                img, _ = self.dataset[i]
                query_imgs.append(img)
                query_lbls.append(local_label)

        support_images = torch.stack(support_imgs)
        support_labels = torch.tensor(support_lbls)
        query_images   = torch.stack(query_imgs)
        query_labels   = torch.tensor(query_lbls)

        if device is not None:
            support_images = support_images.to(device)
            support_labels = support_labels.to(device)
            query_images   = query_images.to(device)
            query_labels   = query_labels.to(device)

        return support_images, support_labels, query_images, query_labels


def get_split_sampler(split_root: str, n_way: int, k_shot: int,
                      q_query: int = 15, augment: bool = False) -> EpisodeSampler:
    """Convenience factory: build dataset + sampler in one call."""
    ds = OmniglotDataset(split_root, augment_rotations=augment)
    print(f"  Loaded {split_root}  ->  {ds.num_classes} classes, {len(ds)} images")
    return EpisodeSampler(ds, n_way=n_way, k_shot=k_shot, q_query=q_query)
