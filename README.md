# Evaluating Attention-Guided Stroke Location Inversion for Explainable Sketch Recognition: A Paired Multi-Seed Study

Explainable AI for human sketch recognition. This repository investigates whether internal ViT self-attention weights can accelerate **Stroke Location Inversion (SLI)** a technique that optimizes randomized stroke positions to recover classifier confidence by prioritizing strokes during gradient-based inversion (**AG-SLI**).

Built on top of the ViT-based [SketchXAI](https://github.com/WinKawaks/SketchXAI) architecture.

## Highlights

- **86.13% validation accuracy** and **86.31% test accuracy** training a ViT-based sketch classifier from scratch on a 90,000-sketch QuickDraw subset (30 categories), in 10 epochs.
- Two AG-SLI formulations evaluated across a staged, multi-seed empirical protocol:
  - **Continuous attention-weighted gradient scaling** (initial formulation) scales per-stroke gradients proportionally to final-layer $\mathrm{CLS}$-to-stroke attention; failed to replicate across independent cohorts (median convergence changes from $-47.8\%$ to $+40.0\%$).
  - **Rank-based top-$k$ attention boost with temporal decay** (refined formulation) — averages attention over the final 4 transformer layers and applies a fixed $2\times$ gradient boost to the top 30% most-attended strokes, linearly decaying to $1\times$ over the first half of optimization ($d = 0.5$). While this initially appeared to reduce median iterations by $14.3\%\text{--}33.3\%$ on post-hoc identified hard-case cohorts ($\ge 5$ baseline steps), a **strictly paired, multi-seed ablation** ($n = 87$ hard cases, identical initial stroke layouts across seeds 2-4) showed **no statistically significant speedup** over uniform SLI (median 9 vs. 8 iterations, $p = 0.44$ on seed 2; $p_{\text{3-seed}} = 0.19$), and no difference between attention-guided top-$k$ and random top-$k$ boosting ($p_{\text{3-seed}} = 0.81$).
- **Negligible per-step overhead** on an NVIDIA Tesla T4 GPU ($34.29 \pm 0.77\,\text{ms}$ for uniform SLI vs. $33.96 \pm 0.74\,\text{ms}$ for rank-based AG-SLI per step at batch size 1).
- Qualitative recovery panels comparing uniform SLI and rank-based AG-SLI trajectories alongside paired hard-case examples.

## Repository structure

```text
sketchxai-agsli/
├── checkpoints/
│   └── README.md              # Information about trained model checkpoints
├── notebooks/
│   └── evaluating-ag-sli-for-explainable-sketch-recog.ipynb
├── .gitignore                 # Git ignored files and directories
├── README.md                  # Project documentation
├── app.py                     # Interactive Streamlit demo
├── categories.pkl             # Sketch category labels
├── requirements.txt           # Python dependencies
└── sketch_transformer.py      # Vision Transformer model architecture
```

