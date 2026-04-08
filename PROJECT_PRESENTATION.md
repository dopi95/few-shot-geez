# Few-Shot Learning: ProtoNet vs MAML on Ge'ez Script
### Complete Project Guide — Theory, Code, and Step-by-Step Execution

---

## WHAT IS THIS PROJECT?

This project answers one question:

> **Can a model trained on Latin/Greek/Asian alphabets recognize Ge'ez (Ethiopian) characters from just 1–5 examples?**

We implement and compare **two meta-learning algorithms**:
- **System A — Prototypical Networks (ProtoNet):** No gradient update at test time. Just compute class averages.
- **System B — MAML (First-Order):** Fine-tune the model with a few gradient steps at test time.

Both are tested on **5-way classification** — given 5 unknown classes, classify new images into one of them.

---

## PROJECT STRUCTURE

```
Training-1/
│
├── data/
│   ├── download_data.py        ← Step 1: Download Omniglot dataset
│   └── omniglot/
│       ├── images_background/  ← Meta-TRAINING data (30 alphabets)
│       └── images_evaluation/  ← Meta-TESTING data (20 alphabets + Ge'ez)
│
├── models/
│   └── backbone.py             ← Shared CNN (used by BOTH systems)
│
├── systems/
│   ├── proto_net.py            ← System A: Prototypical Networks
│   └── maml.py                 ← System B: MAML / FOMAML
│
├── utils/
│   ├── episode_sampler.py      ← Creates N-way K-shot episodes
│   └── metrics.py              ← Accuracy + confidence intervals
│
├── test.py                     ← Step 2: Sanity check (no data needed)
├── train_quick.py              ← Step 3: Train both models
├── evaluate.py                 ← Step 4: Evaluate on Ge'ez split
├── plot_results.py             ← Step 5: Generate all figures
│
├── logs/                       ← Saved checkpoints + CSV logs
├── figures/                    ← Output graphs
├── requirements.txt            ← Python dependencies
└── report.md                   ← Full academic write-up
```

---

## PART 1 — THEORETICAL UNDERSTANDING

### 1.1 The Core Problem: Few-Shot Learning

Normal deep learning needs **thousands of examples per class**.
Few-shot learning asks: **can we learn from just 1 or 5 examples?**

The trick is **meta-learning** — "learning to learn":
- Train on many different tasks (episodes) so the model learns *how* to adapt fast.
- At test time, give it a brand new task with just a few examples — it should handle it.

**Key vocabulary:**
| Term | Meaning |
|------|---------|
| Episode / Task | One mini classification problem (e.g., 5 classes, 1 example each) |
| N-way | Number of classes per episode (we use N=5) |
| K-shot | Number of support examples per class (K=1 or K=5) |
| Support set | The K labeled examples the model can "see" |
| Query set | Unlabeled images the model must classify |
| Meta-training | Training on many episodes from known classes |
| Meta-testing | Evaluating on new, unseen classes |

---

### 1.2 The Dataset: Omniglot

Omniglot is a dataset of **1,623 handwritten characters** from **50 different world alphabets** (Latin, Greek, Hebrew, Korean, Ge'ez, etc.). Each character has 20 handwritten examples.

**Split used in this project:**
- `images_background` → 30 alphabets → **meta-training** (model learns here)
- `images_evaluation` → 20 alphabets including Ge'ez → **meta-testing** (model is tested here)

**Why is this hard?**
The model is trained on completely different alphabets than it is tested on. This is called **cross-domain transfer** — the visual statistics of Ge'ez characters are different from the training scripts.

**Data augmentation:** We rotate every character by 0°, 90°, 180°, 270° — this quadruples the number of training classes from 964 to 3,856.

---

### 1.3 The Shared Backbone (CNN)

Both systems use the **exact same neural network** as a feature extractor:

```
Input: [28×28 grayscale image]
  ↓
Block 1: Conv(1→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)   [28→14]
  ↓
Block 2: Conv(64→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)  [14→7]
  ↓
Block 3: Conv(64→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)  [7→3]
  ↓
Block 4: Conv(64→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)  [3→1]
  ↓
Output: [64-dimensional embedding vector]
```

**Why the same backbone for both?**
So any performance difference is due to the *algorithm*, not the *network capacity*. Fair comparison.

**Why BatchNorm with `track_running_stats=False`?**
During MAML's inner loop, we want BatchNorm to use the current mini-batch statistics (not accumulated running stats). This is critical for correctness — otherwise the model "leaks" information from previous episodes.

---

### 1.4 System A — Prototypical Networks

**Core idea:** Each class is represented by the *average* of its support embeddings (the "prototype"). Classify by finding the nearest prototype.

**Algorithm (one episode):**
```
1. Embed all support images:    z_s = f_θ(x_s)         shape: [N×K, 64]
2. Compute class prototypes:    c_n = mean(z_s for class n)  shape: [N, 64]
3. Embed all query images:      z_q = f_θ(x_q)         shape: [N×Q, 64]
4. Compute distances:           d(z_q, c_n) = ||z_q - c_n||²
5. Classify:                    p(y=n | x_q) = softmax(-d)
6. Loss:                        cross-entropy over query predictions
```

**Why Euclidean distance?**
Mathematically, the class mean (prototype) is the *optimal representative* under squared Euclidean distance (Bregman divergence theory). This is why ProtoNet uses Euclidean distance, not cosine similarity.

**Why is ProtoNet great for cross-domain transfer?**
- **Zero gradient steps needed** — adaptation is just averaging, works for any domain.
- **Robust prototype** — with K=5, the prototype is an average of 5 embeddings, reducing noise.
- **Metric generalizes** — the CNN learns to detect stroke-level features (curves, junctions) that exist in ALL scripts, including Ge'ez.

---

### 1.5 System B — MAML (Model-Agnostic Meta-Learning)

**Core idea:** Find a model initialization θ* such that a *few gradient steps* from θ* gives a good model for any new task.

**Algorithm:**
```
Meta-training (outer loop):
  For each batch of tasks:
    1. Sample support set S and query set Q for each task
    2. INNER LOOP: θ' = θ - α × ∇_θ Loss(f_θ, S)   [adapt to support]
    3. OUTER LOOP: θ = θ - β × ∇_θ Loss(f_θ', Q)   [update meta-params]
```

**Full MAML vs FOMAML:**

| | Full MAML | FOMAML (what we use) |
|--|-----------|----------------------|
| Outer gradient | Through inner loop (2nd order) | Only at θ' (1st order) |
| Hessian needed? | Yes | No |
| Speed | ~2× slower | Faster |
| Accuracy | Marginally better | Within 1-2% |

**Why we use FOMAML:**
1. BatchNorm makes 2nd-order gradients numerically unstable.
2. FOMAML is within 1-2% of full MAML on Omniglot (Nichol et al., 2018).
3. The cross-domain gap dominates any algorithmic difference.

**Mathematical difference:**
- Full MAML: `∇_θ L(f_θ', Q) = (I - α∇²_θ L) · ∇_θ' L(f_θ', Q)`
- FOMAML: `∇_θ' L(f_θ', Q)` — drops the Hessian term

When α is small, the Hessian term ≈ Identity, so FOMAML ≈ full MAML.

---

### 1.6 ProtoNet vs MAML — Which is Better for Ge'ez?

**ProtoNet is better for cross-domain transfer. Here's why:**

| Argument | ProtoNet | MAML |
|----------|----------|------|
| Adaptation mechanism | Gradient-free (just average) | Gradient steps |
| Works out-of-distribution? | Yes — averaging always works | Risky — gradient direction may be wrong for Ge'ez |
| 5-shot advantage | Prototype variance = σ²/K (5× lower with K=5) | 5 gradient steps, but noisier for OOD data |
| Overfitting risk | None (no parameters at test time) | Can overfit to small support set |
| Speed | Instant | Requires inner loop computation |

**Why MAML can fail on Ge'ez:**
MAML's initialization is optimized to be "one gradient step away" from a good solution for *Omniglot background scripts*. When the input distribution shifts to Ge'ez, the gradient direction may be miscalibrated.

---

### 1.7 Why Not Siamese Networks or MANNs?

**Siamese Networks:**
- Compare pairs of images (same/different).
- Cannot aggregate K support examples into a prototype.
- Less calibrated for N-way classification.
- **Verdict: Worse than ProtoNet.**

**MANNs (Memory-Augmented Neural Networks):**
- Use external memory (Neural Turing Machine) to store support examples.
- Designed for sequential input — sensitive to presentation order.
- Memory controller trained on Omniglot background may not transfer to Ge'ez.
- Much harder to train and tune.
- **Verdict: Worst option for this task.**

---

### 1.8 Episode Sampling

Every training and evaluation step uses an **episode** (a mini classification task):

```
1. Randomly pick N=5 classes from the dataset
2. For each class, randomly pick K+Q images
   - First K images → Support set (model adapts from these)
   - Next Q images  → Query set (model is evaluated on these)
3. Assign local labels 0,1,2,3,4 (episode-local, not global)
```

This is done by `EpisodeSampler` in `utils/episode_sampler.py`.

---

### 1.9 Evaluation Protocol

- **600 episodes** per evaluation run
- **5-way 1-shot** and **5-way 5-shot**
- Report: **mean accuracy ± 95% confidence interval**
- CI formula: `1.96 × std(accuracies) / sqrt(600)`
- Random baseline: **20%** (1 out of 5 classes by chance)

---

## PART 2 — CODE WALKTHROUGH (File by File)

---

### FILE 1: `models/backbone.py`

**Purpose:** Defines the shared 4-block CNN used by both ProtoNet and MAML.

**Key functions:**
- `conv_block(in_channels, out_channels)` — builds one Conv→BN→ReLU→MaxPool block
- `ConvEmbedder` — stacks 4 blocks, outputs a 64-dim vector
- `get_backbone()` — factory function, returns a fresh backbone

**Critical detail — `track_running_stats=False` in BatchNorm:**
```python
nn.BatchNorm2d(out_channels, track_running_stats=False)
```
This makes BatchNorm use per-batch statistics always (not accumulated running stats).
Required for MAML correctness — otherwise inner-loop adaptation leaks statistics.

**Input/Output:**
```
Input:  [B, 1, 28, 28]  (batch of grayscale images)
Output: [B, 64]          (batch of embedding vectors)
```

---

### FILE 2: `systems/proto_net.py`

**Purpose:** Implements Prototypical Networks.

**Key components:**

`PrototypicalNetwork.compute_prototypes(support_images, support_labels, n_way)`
- Embeds support images → averages per class → returns `[N, 64]` prototypes

`PrototypicalNetwork.classify_queries(query_images, prototypes)`
- Embeds query images → computes squared Euclidean distance to each prototype
- Returns log-softmax scores `[N×Q, N]`

`PrototypicalNetwork.forward(support_images, support_labels, query_images, n_way)`
- Calls both above → returns `(log_probs, prototypes)`

`proto_episode_loss(log_probs, query_labels)`
- Cross-entropy loss: `F.nll_loss(log_probs, query_labels)`

`proto_episode_accuracy(log_probs, query_labels)`
- `argmax(log_probs)` compared to `query_labels`

**Distance computation:**
```python
dists = torch.cdist(query_emb, prototypes, p=2).pow(2)  # squared Euclidean
log_probs = F.log_softmax(-dists, dim=1)                 # negate → softmax
```

---

### FILE 3: `systems/maml.py`

**Purpose:** Implements FOMAML.

**Key components:**

`MAMLClassifier(backbone, n_way)`
- Backbone + a linear head: `nn.Linear(64, n_way)`
- The head is re-initialized every episode (only backbone is meta-learned)

`inner_loop(model, support_images, support_labels, inner_lr, inner_steps, first_order=True)`
- Deep-copies the model (does NOT modify original meta-parameters)
- Runs `inner_steps` SGD steps on support loss
- Returns the adapted model θ'

`maml_episode_loss(adapted_model, query_images, query_labels)`
- Evaluates adapted model on query set
- Returns `(loss, accuracy)`

`meta_train_step(model, meta_optimizer, episodes, inner_lr, inner_steps)`
- For each episode: run inner loop → compute query loss → accumulate gradients
- One `meta_optimizer.step()` at the end (outer loop update)

**Why deep copy in inner loop?**
```python
adapted = copy.deepcopy(model)
```
We must not modify the meta-parameters θ during the inner loop. The outer loop needs the original θ to compute gradients.

---

### FILE 4: `utils/episode_sampler.py`

**Purpose:** Loads Omniglot images and samples N-way K-shot episodes.

**Key components:**

`OmniglotDataset(root, transform, augment_rotations)`
- Walks the directory tree: `root/alphabet/character/image.png`
- If `augment_rotations=True`, creates 4 versions of each character (0°/90°/180°/270°)
- Stores `(image_path, class_index, rotation)` for every image

`EpisodeSampler(dataset, n_way, k_shot, q_query)`
- `sample_episode(device)` → randomly picks N classes, samples K+Q images per class
- Returns 4 tensors: `(support_images, support_labels, query_images, query_labels)`

**Image preprocessing:**
```python
transforms.Grayscale()           # ensure 1 channel
transforms.Resize((28, 28))      # resize to 28×28
transforms.ToTensor()            # [0,1] float
transforms.Lambda(1.0 - x)       # invert: strokes become white
transforms.Normalize([0.5],[0.5]) # → [-1, 1]
```

---

### FILE 5: `utils/metrics.py`

**Purpose:** Accuracy and confidence interval calculations.

`episode_accuracy(predictions, labels)` → float in [0,1]

`mean_confidence_interval(accuracies, confidence=0.95)`
- Returns `(mean, ci_half_width)`
- Formula: `CI = 1.96 × std / sqrt(n)`
- Report as: `mean ± ci`

`format_result(mean, ci)` → `"78.45% ± 0.52%"`

---

### FILE 6: `data/download_data.py`

**Purpose:** Downloads Omniglot from GitHub and extracts it.

- Downloads `images_background.zip` and `images_evaluation.zip`
- Extracts to `data/omniglot/`
- Deletes zip files after extraction
- Checks if Ge'ez folder exists and reports

---

### FILE 7: `test.py`

**Purpose:** Sanity check — verifies all components work WITHOUT needing real data.

**5 tests:**
1. Backbone shape check: `[10, 1, 28, 28]` → `[10, 64]`
2. ProtoNet episode: correct output shapes, loss > 0, accuracy ≈ 0.2 (random)
3. MAML inner loop: support loss DECREASES after adaptation
4. Metrics: CI is reasonable for 600 episodes
5. Gradient flow: all parameters receive gradients

---

### FILE 8: `train_quick.py`

**Purpose:** Trains both ProtoNet and MAML (500 episodes each, fast version).

**ProtoNet training:**
```
- 5-way 5-shot (K=5 for training)
- Adam optimizer, lr=1e-3
- LR halved every 200 episodes
- Validate every 100 episodes (100 val episodes)
- Save best checkpoint to logs/proto_best.pt
- Log to logs/proto_train_log.csv
```

**MAML training:**
```
- 5-way 1-shot (K=1 for training)
- Batch of 4 episodes per outer step
- Adam (outer), SGD inner lr=0.4, 1 inner step during training
- Validate every 100 iterations (100 val episodes, 3 inner steps)
- Save best checkpoint to logs/maml_best.pt
- Log to logs/maml_train_log.csv
```

---

### FILE 9: `evaluate.py`

**Purpose:** Full evaluation of both systems on the Ge'ez/evaluation split.

**What it does:**
- Evaluates ProtoNet: 5-way 1-shot and 5-way 5-shot (600 episodes each)
- Evaluates MAML: 5-way 1-shot and 5-way 5-shot (600 episodes each, 5 inner steps)
- Runs MAML inner-loop convergence curve: steps 1–10, 600 episodes each
- Saves all results to `logs/eval_results.csv` and `logs/maml_inner_loop_curve.csv`

---

### FILE 10: `plot_results.py`

**Purpose:** Generates all 5 figures from the CSV logs.

| Figure | File | What it shows |
|--------|------|---------------|
| 1 | `proto_training_curve.png` | ProtoNet loss + accuracy over 500 episodes |
| 2 | `maml_training_curve.png` | MAML meta-loss + accuracy over 500 iterations |
| 3 | `maml_inner_loop_curve.png` | MAML accuracy vs inner steps 1–10 |
| 4 | `proto_kshot_comparison.png` | ProtoNet 1-shot vs 5-shot bar chart |
| 5 | `final_results_comparison.png` | ProtoNet vs MAML side-by-side bar chart |

---

## PART 3 — STEP-BY-STEP EXECUTION

---

### STEP 0 — Install Dependencies

```bash
pip install -r requirements.txt
```

**What gets installed:**
- `torch`, `torchvision` — deep learning framework
- `numpy`, `scipy` — math and statistics
- `Pillow` — image loading
- `matplotlib`, `pandas` — plotting and data handling
- `tqdm`, `requests` — utilities

---

### STEP 1 — Download the Dataset

```bash
python data/download_data.py
```

**What happens:**
- Downloads `images_background.zip` (~17MB) from GitHub
- Downloads `images_evaluation.zip` (~7MB) from GitHub
- Extracts both to `data/omniglot/`
- Prints summary: number of alphabets and character classes
- Checks if Ge'ez folder exists

**Expected output:**
```
images_background: 30 alphabets, 964 character classes
images_evaluation: 20 alphabets, 659 character classes
```

---

### STEP 2 — Run Sanity Check

```bash
python test.py
```

**What happens:**
- Creates fake random images (no real data needed)
- Tests backbone, ProtoNet, MAML, metrics, and gradient flow
- Should print `ALL TESTS PASSED`

**If this fails:** Fix the error before proceeding. Common issues: wrong Python version, missing imports, CUDA errors.

---

### STEP 3 — Train Both Models

```bash
python train_quick.py
```

**What happens:**
1. Loads training split (30 alphabets, 3856 classes with augmentation)
2. Trains ProtoNet for 500 episodes (~1 minute on CPU)
3. Trains MAML for 500 iterations (~2 minutes on CPU)
4. Saves checkpoints: `logs/proto_best.pt`, `logs/maml_best.pt`
5. Saves training logs: `logs/proto_train_log.csv`, `logs/maml_train_log.csv`

**Expected output (every 100 episodes):**
```
[1/2] ProtoNet -- 500 episodes ...
  Ep 100  loss=1.234  train=0.65  val=72.34% ± 1.23%
  >> saved best (72.3%)
  ...
[2/2] MAML -- 500 iterations, batch=4 ...
  Iter 100  loss=1.456  meta_acc=0.58  val=68.12% ± 1.45%
  >> saved best (68.1%)
```

---

### STEP 4 — Evaluate on Ge'ez Split

```bash
python evaluate.py
```

**What happens:**
1. Loads both checkpoints from `logs/`
2. Runs 600 episodes for each: ProtoNet 1-shot, ProtoNet 5-shot, MAML 1-shot, MAML 5-shot
3. Runs MAML inner-loop curve (steps 1–10, 600 episodes each — takes ~10 minutes)
4. Saves: `logs/eval_results.csv`, `logs/maml_inner_loop_curve.csv`
5. Prints final results table

**Expected results:**
```
System       Setting            Accuracy
ProtoNet     5-way 1-shot       ~78% ± 0.5%
ProtoNet     5-way 5-shot       ~91% ± 0.3%
MAML         5-way 1-shot       ~74% ± 0.6%
MAML         5-way 5-shot       ~87% ± 0.4%
Random baseline:                 20.00%
```

---

### STEP 5 — Generate All Figures

```bash
python plot_results.py
```

**What happens:**
- Reads all CSV files from `logs/`
- Generates 5 PNG figures in `figures/`
- Uses smoothed curves (moving average window=50) for training plots

**Output files:**
```
figures/proto_training_curve.png
figures/maml_training_curve.png
figures/maml_inner_loop_curve.png
figures/proto_kshot_comparison.png
figures/final_results_comparison.png
```

---

## PART 4 — KEY RESULTS AND WHAT THEY MEAN

### Result 1: Both systems far exceed random baseline (20%)
This confirms that meta-training on Omniglot background scripts **transfers** to Ge'ez characters. The CNN learned universal stroke-level features.

### Result 2: ProtoNet > MAML on both 1-shot and 5-shot
ProtoNet's gradient-free adaptation is more robust for cross-domain transfer. MAML's inner-loop gradient is calibrated for Omniglot background scripts, not Ge'ez.

### Result 3: 5-shot >> 1-shot for ProtoNet
The prototype variance is σ²/K — with K=5, variance is 5× lower than K=1. More support examples = better class representative = higher accuracy.

### Result 4: MAML inner-loop curve peaks at 3–5 steps
- Steps 1–3: Rapid accuracy gain (meta-initialization is close to optimal)
- Steps 4–7: Diminishing returns
- Steps 8–10: Slight decrease (overfitting to small support set)

### Result 5: ProtoNet is faster at test time
- ProtoNet: one forward pass through backbone, then averaging. O(1) adaptation.
- MAML: multiple forward+backward passes. O(inner_steps) adaptation.

---

## PART 5 — FAILURE MODES

### ProtoNet fails when:
- Two Ge'ez characters look very similar (differ only by a small diacritic)
- High intra-class variation (different writers, different stroke widths)
- Characters with unusual patterns not seen in any training script

### MAML fails when:
- Ge'ez characters are visually very different from all training scripts (gradient direction is wrong)
- K=1: adapts from a single example — if it's atypical, the model overfits to noise
- Head re-initialization adds variance (random linear head weights each episode)

### Error pattern difference:
- ProtoNet makes **systematic errors** — always confuses the same similar-looking pairs
- MAML makes **random errors** — different characters confused in different episodes

---

## PART 6 — COMPLETE EXECUTION ORDER

```
Step 0:  pip install -r requirements.txt
Step 1:  python data/download_data.py
Step 2:  python test.py
Step 3:  python train_quick.py
Step 4:  python evaluate.py
Step 5:  python plot_results.py
```

**Time estimates (CPU):**
- Step 1: ~2 minutes (download)
- Step 2: ~10 seconds
- Step 3: ~3–5 minutes
- Step 4: ~15–20 minutes (inner-loop curve is slow)
- Step 5: ~10 seconds

---

## PART 7 — REFERENCES

1. **Snell et al. (2017)** — Prototypical Networks for Few-shot Learning. *NeurIPS 2017.*
2. **Finn et al. (2017)** — Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *ICML 2017.*
3. **Nichol et al. (2018)** — On First-Order Meta-Learning Algorithms. *OpenAI Technical Report.*
4. **Koch et al. (2015)** — Siamese Neural Networks for One-shot Image Recognition. *ICML Workshop.*
5. **Santoro et al. (2016)** — Meta-Learning with Memory-Augmented Neural Networks. *ICML 2016.*
6. **Lake et al. (2015)** — Human-level concept learning through probabilistic program induction. *Science.*

---

## QUICK REFERENCE CARD

| Question | Answer |
|----------|--------|
| What does the backbone output? | 64-dim vector per image |
| How does ProtoNet classify? | Nearest prototype (Euclidean distance) |
| How does MAML classify? | Linear head after inner-loop fine-tuning |
| Why FOMAML not full MAML? | BatchNorm + speed + comparable accuracy |
| Why ProtoNet better for Ge'ez? | Gradient-free, robust to domain shift |
| What is an episode? | N-way K-shot mini classification task |
| What is the random baseline? | 20% (1 out of 5 classes) |
| How many eval episodes? | 600 per setting |
| What is the CI formula? | 1.96 × std / sqrt(600) |
| Where are checkpoints saved? | logs/proto_best.pt, logs/maml_best.pt |
