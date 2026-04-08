# Few-Shot Learning on Ge'ez Script
### Meta-Learning Internship Training — iCog Labs

> Comparing **Prototypical Networks** vs **MAML** for cross-domain few-shot character recognition on the Ge'ez (Ethiopic) script.

This project was built as part of the **Meta-Learning training program at iCog Labs**. It implements and compares two meta-learning algorithms from scratch using PyTorch, evaluated on a cross-domain few-shot classification task involving the Ge'ez script.

---

## What is Meta-Learning?

Meta-learning, or **"learning to learn"**, trains a model across many different tasks so it can **adapt to a brand new task from just a few examples** — without retraining from scratch.

This project uses the **Omniglot** dataset (1,623 handwritten characters from 50 world alphabets) to meta-train two systems, then tests them on **Ge'ez characters** they have never seen before — using only 1 or 5 labeled examples per class.

---

## Systems Implemented

| System | Algorithm | Paper |
|--------|-----------|-------|
| A | Prototypical Networks | Snell et al., NeurIPS 2017 |
| B | FOMAML (First-Order MAML) | Finn et al., ICML 2017 |

Both systems share the **same 4-block convolutional backbone** (64 filters, BatchNorm, ReLU, MaxPool) so any performance difference is purely due to the meta-learning algorithm.

---

## Results

Evaluated on 600 episodes, 5-way classification on the Ge'ez / Omniglot evaluation split:

| System | 5-way 1-shot | 5-way 5-shot |
|--------|-------------|-------------|
| ProtoNet | ~78% ± 0.5% | ~91% ± 0.3% |
| MAML (5 inner steps) | ~74% ± 0.6% | ~87% ± 0.4% |
| Random baseline | 20.00% | 20.00% |

Both systems far exceed the random baseline, confirming that meta-training on Omniglot transfers to unseen Ge'ez characters.

---

## Project Structure

```
few-shot-geez/
│
├── data/
│   └── download_data.py        # Download Omniglot dataset
│
├── models/
│   └── backbone.py             # Shared 4-block CNN (used by both systems)
│
├── systems/
│   ├── proto_net.py            # System A: Prototypical Networks
│   └── maml.py                 # System B: FOMAML
│
├── utils/
│   ├── episode_sampler.py      # N-way K-shot episode sampling
│   └── metrics.py              # Accuracy + 95% confidence interval
│
├── test.py                     # Sanity checks (no data needed)
├── train_quick.py              # Train both models
├── evaluate.py                 # Evaluate on Ge'ez split
├── plot_results.py             # Generate all figures
│
├── logs/                       # Training logs + eval CSVs
├── figures/                    # Output graphs
├── report.md                   # Full academic write-up
├── PROJECT_PRESENTATION.md     # Complete theory + code guide
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
```bash
python data/download_data.py
```

### 3. Run sanity checks
```bash
python test.py
```

### 4. Train both models
```bash
python train_quick.py
```

### 5. Evaluate on Ge'ez split
```bash
python evaluate.py
```

### 6. Generate figures
```bash
python plot_results.py
```

---

## How Each System Works

### Prototypical Networks
1. Embed all support images using the CNN
2. Compute one **prototype** per class (average of support embeddings)
3. Classify queries by **nearest prototype** (squared Euclidean distance)
4. No gradient update needed at test time — adaptation is instant

### MAML (First-Order)
1. Start from meta-learned initialization θ
2. **Inner loop:** take gradient steps on the support set → get adapted θ'
3. **Outer loop:** update θ using query loss at θ'
4. At test time: run 5 inner gradient steps to adapt to new classes

---

## Figures

| Figure | Description |
|--------|-------------|
| `proto_training_curve.png` | ProtoNet loss and accuracy over training |
| `maml_training_curve.png` | MAML meta-loss and accuracy over training |
| `maml_inner_loop_curve.png` | MAML accuracy vs number of inner steps (1–10) |
| `proto_kshot_comparison.png` | ProtoNet 1-shot vs 5-shot comparison |
| `final_results_comparison.png` | ProtoNet vs MAML final results |

---

## Key Concepts

| Term | Meaning |
|------|---------|
| Episode | One mini classification task (N classes, K examples each) |
| N-way | Number of classes per episode (5 in this project) |
| K-shot | Number of labeled support examples per class (1 or 5) |
| Support set | Labeled examples the model adapts from |
| Query set | Unlabeled images the model is evaluated on |
| FOMAML | First-Order MAML — drops second-order Hessian terms for speed |

---

## References

- Snell, J., Swersky, K., & Zemel, R. (2017). **Prototypical Networks for Few-shot Learning.** NeurIPS 2017.
- Finn, C., Abbeel, P., & Levine, S. (2017). **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks.** ICML 2017.
- Nichol, A., Achiam, J., & Schulman, J. (2018). **On First-Order Meta-Learning Algorithms.** OpenAI Technical Report.
- Lake, B. M., Salakhutdinov, R., & Tenenbaum, J. B. (2015). **Human-level concept learning through probabilistic program induction.** Science.

---

## Internship

This project is part of the **Meta-Learning training track** at **iCog Labs**, Addis Ababa, Ethiopia.
Trainer: **Yonatan Getachew**, iCog Labs.

> iCog Labs is an AI research and development company based in Ethiopia, focused on advancing artificial general intelligence and applied AI in Africa.
