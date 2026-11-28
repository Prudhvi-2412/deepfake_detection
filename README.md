# A Spatial–Frequency Aware Framework for Robust Deepfake Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/rosenblatt005/deepfake-detection)
[![Kaggle Checkpoints](https://img.shields.io/badge/Kaggle-Weights%20%26%20Dataset-20BEFF.svg)](https://www.kaggle.com/datasets/reva2005/defax-spatial-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Official Repository for the B.Tech Capstone Thesis**  
> **Institution:** Indian Institute of Information Technology Sri City (IIIT Sri City)  
> **Authors:** Dompaka Revanth Kumar ([@Rosenblatt005](https://github.com/Rosenblatt005)) & K Prudhvi Sai Ram  

---

##  Executive Summary

State-of-the-art spatial deepfake detectors (e.g., DeFaX, DINOv2-based backbones) attain near-perfect accuracy (>99.5%) on uncompressed benchmark datasets. However, they suffer catastrophic performance degradation when exposed to lossy compression in the wild (e.g., social media re-encoding, JPEG compression), dropping to ~58% accuracy under quality factor $Q=30$. Conversely, pure frequency-domain models (wavelet/DCT baselines) are resilient against compression noise but struggle with generator bias, false alarms on high-frequency camera sensor noise, and poor cross-generator zero-shot generalization.

This project introduces an **Entropy-Gated Cross-Attention Framework** that unifies frozen Spatial features with Multi-Level Discrete Wavelet Transform (Haar DWT) features via dynamic predictive uncertainty:

1. **JPEG Compression Crossover Analysis:** Quantifies the precise failure threshold where spatial feature representations collapse relative to frequency signals ($\sim Q=55$).
2. **Entropy-Gated Fusion ($\alpha$-Gate):** An information-theoretic gating mechanism driven by Shannon entropy $H(p)$, computing dynamic weight $\alpha \in [0, 1]$ directly from spatial prediction certainty without requiring manual degradation flags or handcrafted quality estimators.
3. **Dual-Branch Complementarity:** Preserves spatial precision on pristine inputs (**99.60% Acc, 0.9998 ROC-AUC**) while boosting extreme compression robustness (**62.81% Acc at JPEG Q30**, a **+4.52% absolute gain** over spatial baselines).
4. **49-Patch Interpretability:** Produces dense token-level tampering heatmaps ($7 \times 7$ grid), verifying localized forensic grounding (IoU $0.3413$ on manipulated regions vs. $1.0000$ on pristine controls).

---

##  Core Insights & Motivation

```
Accuracy (%)
  100% |  Spatial (99.6%) ──────┐
       |                        \
   80% |   Frequency (72.9%) ────\──── (70.8% @ Q30)  [Compression-Resilient]
       |                          \  Cross-over @ Q55
   60% |                           └──> (58.3% @ Q30) [Spatial Feature Collapse]
       +-------------------------------------------------->
         Clean (Q100)      Q70          Q50          Q30     Compression
```

### Why Does Fusion Outperform Individual Streams?
- **Spatial Alone:** Overfits to fine-grained visual artifacts and pixel disparities. Under aggressive quantization ($Q \le 50$), high-frequency edge information is scrubbed by JPEG Discrete Cosine Transform (DCT) quantization tables, inducing spatial attention drift and classification collapse.
- **Frequency Alone:** Captures structural energy distributions across decomposition sub-bands (LL, LH, HL, HH). While resistant to quantization, it lacks high-level semantic context, misclassifying studio lighting or camera sensor ISO noise as forgery artifacts.
- **Our Entropy-Gated Fusion:** Employs an uncertainty regulator. When spatial logits are confident ($H(p) \to 0$), spatial tokens dominate the classification path. When compression degrades the spatial signal, spatial entropy spikes ($H(p) \to 1$), dynamically routing the model to query invariant frequency tokens via multi-head cross-attention.

---

##  Model Architecture
```
                        ┌───────────────────────────────────────────────┐
                        │               Input Face Crop X               │
                        │             [224 x 224 x 3] (RGB)             │
                        └───────┬───────────────────────────────┬───────┘
                                │                               │
            ┌───────────────────┴──────────┐   ┌────────────────┴───────────────────┐
            │        SPATIAL STREAM        │   │          FREQUENCY STREAM          │
            │        (DeFaX) [FROZEN]      │   │     (2-Level Haar DWT) [FROZEN]    │
            │  Swin-B ViT + EfficientNet   │   │     7 Dedicated Conv Branches      │
            └───────────┬──────────────┬───┘   └───┬────────────────────────────┬───┘
                        │              │           │                            │
                 Spatial Tokens    Spatial Logits Freq Logits              Freq Tokens
                      F_S             l_S         l_F                          F_F
                [B x 49 x 1024]     [B x 2]     [B x 2]                  [B x 49 x 1024]
                        │              │           │                            │
                        │              ▼           ▼                            │
                        │       ┌─────────────────────────┐                     │
                        │       │    UNCERTAINTY GATE     │                     │
                        │       │   Softmax -> p_S, p_F   │                     │
                        │       │   H(p) = -Σ p log2(p)   │                     │
                        │       │      Shannon Entropy    │                     │
                        │       │      [H_S, H_F] (R^2)   │                     │
                        │       │            │            │                     │
                        │       │            ▼            │                     │
                        │       │       Gating MLP        │                     │
                        │       │ Linear(2->64)->ReLU->   │                     │
                        │       │ Linear(64->1)->Sigmoid  │                     │
                        │       │            │            │                     │
                        │       │            ▼            │                     │
                        │       │    Dynamic Alpha α(X)   │                     │
                        │       │         ∈ (0, 1)        │                     │
                        │       └────────────┬────────────┘                     │
                        │                    │                                  │
                        ▼                    ▼                                  ▼
                ┌───────────────────────────────────────────────────────────────────┐
                │            ENTROPY-GATED CROSS-ATTENTION (4,465,475 Params)       │
                │                                                                   │
                │      Queries (Q) = F_S          Keys/Values (K, V) = F_F          │
                │                                                                   │
                │            Attn = MultiHeadAttention(Q=F_S, K=F_F, V=F_F)         │
                │                                                                   │
                │              F_fused = LayerNorm( F_S + α(X) * Attn )             │
                └────────────────────────────┬──────────────────────────────────────┘
                                             │
                                             ▼
                     Refined Spatial-Frequency Tokens F_fused [B x 49 x 1024]
                                             │
                    ┌────────────────────────┴────────────────────────┐
                    ▼                                                 ▼
     ┌──────────────────────────────┐                 ┌──────────────────────────────┐
     │     GLOBAL CLASSIFICATION    │                 │   DENSE 49-PATCH EVALUATION  │
     │  Global Average Pooling (GAP)│                 │  Individual Token Classifier │
     │              │               │                 │              │               │
     │              ▼               │                 │              ▼               │
     │        MLP Classifier        │                 │ 7 x 7 Tampering Heatmap Grid │
     │              │               │                 │   Active Patches (>0.5)      │
     │              ▼               │                 │              │               │
     │  [P(Fake), P(Real)] Verdict  │                 │    IoU / Dice Localization   │
     └──────────────────────────────┘                 └──────────────────────────────┘

```

### Mathematical Formulation

1. **Shannon Entropy Formulation:**
   $$\hat{p}_S = \text{Softmax}(I_S), \quad \hat{p}_F = \text{Softmax}(I_F)$$
   $$H(p) = - \sum_{c \in \{0, 1\}} p(c) \log \left( p(c) + \epsilon \right)$$

2. **Dynamic Weight Generation:**
   $$\alpha(X) = \sigma \left( \mathbf{W}_2 \cdot \text{ReLU}\left( \mathbf{W}_1 [H(\hat{p}_S); H(\hat{p}_F)] + \mathbf{b}_1 \right) + b_2 \right)$$
   Where $\sigma(\cdot)$ denotes the standard sigmoid activation function, constraining $\alpha(X) \in (0, 1)$.

3. **Gated Cross-Attention Formulation:**
   $$\mathbf{A} = \text{Softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}, \quad \text{where } \mathbf{Q} = \mathbf{F}_S \mathbf{W}_Q, \; \mathbf{K} = \mathbf{F}_F \mathbf{W}_K, \; \mathbf{V} = \mathbf{F}_F \mathbf{W}_V$$
   $$\mathbf{F}_{\text{fused}} = \text{LayerNorm}\left( \mathbf{F}_S + \alpha(X) \cdot \mathbf{A} \right)$$

---

##  Empirical Benchmarks

### 1. Robustness Under JPEG Degradation (Compression Sweep)

Evaluated across progressively severe quantization levels ($Q = 100$ down to $Q = 30$):

| Model Architecture | Clean ($Q=100$) | JPEG $Q=70$ | JPEG $Q=50$ | JPEG $Q=40$ | JPEG $Q=30$ | Notes |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Spatial Stream (DeFaX Baseline)** | **99.63%** | 80.99% | 68.21% | 63.14% | 58.29% | Sharp collapse past $Q \le 55$ |
| **Frequency Stream (Haar DWT)** | 72.86% | 72.41% | 71.95% | 71.30% | **70.78%** | Highly stable; fails semantic fidelity |
| **Late Concatenation** | **99.63%** | 80.99% | 69.42% | 65.49% | 61.20% | Distorts calibrated clean boundaries |
| **Dual-Signal Gated Fusion** | **99.63%** | 80.65% | 68.97% | 65.53% | 61.51% | Static scalar cannot track non-linear noise |
| **Bidirectional Attention (8.93M)** | 99.62% | 80.94% | 69.20% | 65.81% | 61.68% | Excessive parameter overhead |
| **Entropy-Gated Cross-Attention (Ours)**| 99.60% | 80.57% | **69.86%** | **66.65%** | **62.81%** | **Highest Q30 Accuracy among all 7 fusions** |

> **Key Result:** Entropy-Gated Cross-Attention delivers the strongest compression resilience (**62.81% at Q30**, ROC-AUC **0.8208**) while retaining pristine clean performance (**99.60%**). Total trainable fusion parameters: **4,465,475**.

---

### 2. Localization & Interpretability (49-Patch Dense Evaluation)

Using token-level predictions from $\mathbf{F}_{\text{fused}} \in \mathbb{R}^{B \times 49 \times 1024}$ reshaped into a $7 \times 7$ spatial grid:

| Test Sample | Activated Patches (Threshold $\tau = 0.5$) | Localization IoU | Dice Score | Diagnostic Interpretation |
|:---|:---:|:---:|:---:|:---|
| **Deepfake Face (Manipulated)** | 21 / 49 | **0.3413** | **0.5089** | True positive; captures mouth/eyes boundary warping |
| **Pristine Face (Real Control)** | 0 / 49 | **1.0000** | **1.0000** | True negative; zero false activation across facial plane |

---

### 3. Failure Case Analysis & Forensic Diagnostics

| Case Study | Artifact Characteristics | Spatial Prediction | Fused Prediction | Forensic Mechanism |
|:---|:---|:---:|:---:|:---|
| **Gemini SynthID Watermark** | Imperceptible semantic latent mark | False Negative ($P_{\text{fake}} = 0.12$) | Corrected ($P_{\text{fake}} = 0.84$) | DWT high-frequency bands retain subtle lattice shifts |
| **Studio Flash Specular Glare** | High-energy sensor saturation on forehead | False Alarm ($P_{\text{fake}} = 0.91$) | Corrected ($P_{\text{fake}} = 0.18$) | Spatial stream provides semantic contextual anchor |

---

##  Dataset Architecture

We assembled and standardized a balanced **140,000-image forensic benchmark** across multiple generative paradigms:

| Source / Generator Category | Real Images | Fake Images | Total Images | Key Artifact / Manipulation Focus |
|:---|:---:|:---:|:---:|:---|
| **FaceForensics++ (FF++)** | 18,000 | 18,000 | 36,000 | Classic facial reenactment & DeepFakes |
| **Celeb-DF v2** | 12,000 | 12,000 | 24,000 | High-quality edge-blending anomalies |
| **Diffusion / Flow-Matching (SDXL, Midjourney)** | 20,000 | 20,000 | 40,000 | Spectral distribution inconsistencies |
| **GAN-Synthesized (StyleGAN2 / StyleGAN3)** | 20,000 | 20,000 | 40,000 | Checkerboard artifact fingerprints |
| **Total Benchmark** | **70,000** | **70,000** | **140,000** | 80% Train / 10% Validation / 10% Test Split |

---

##  Repository Structure

```
├── btpdeepfake2.ipynb               # Primary training, cross-attention fusion & validation notebook
├── test.tex                         # Complete LaTeX manuscript / conference draft
├── haarcascade_frontalface_default.xml # Haar Cascade facial detector for automated alignment
├── checkpoints/                     # Model weights & gating checkpoints
│   ├── spatial_defax_frozen.pth     # Frozen spatial backbone weights
│   ├── frequency_dwt_frozen.pth     # Frozen Haar DWT frequency backbone weights
│   └── entropy_cross_attention_best.pth # Trained Entropy-Gated Fusion Module (4.46M params)
├── assets/                          # Architecture diagrams, figures, and benchmark plots
└── README.md                        # Documentation & reproduction guide
```

---

##  Quick Start & Inference

### 1. Installation & Environment Setup

```bash
git clone https://github.com/Rosenblatt005/deepfake-detection.git
cd deepfake-detection
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install PyWavelets opencv-python Pillow numpy scikit-learn
```

### 2. Download Pretrained Checkpoints
Download model weights directly from the [Kaggle Dataset](https://www.kaggle.com/datasets/reva2005/defax-spatial-checkpoints) or load them via Hugging Face Hub:

```python
import torch
import torch.nn as nn
import pywt

# Example: Initializing the Entropy-Gated Cross-Attention Module
class EntropyGatedFusion(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, F_S, F_F, H_S, H_F):
        # Compute dynamic alpha from Shannon entropies
        H = torch.cat([H_S, H_F], dim=-1)
        alpha = self.gate_mlp(H).unsqueeze(1) # [B, 1, 1]
        
        # Cross-attention: Query=Spatial, Key/Value=Frequency
        attn_out, _ = self.cross_attn(query=F_S, key=F_F, value=F_F)
        
        # Gated dynamic residual addition
        F_fused = self.norm(F_S + alpha * attn_out)
        return F_fused, alpha
```

---

##  Authors & Division of Contributions

| Investigator | Roll Number | Key Core Contributions |
|:---|:---:|:---|
| **Dompaka Revanth Kumar** | S20230010073 | **Spatial & Fusion Architecture Lead:**<br>• DeFaX spatial backbone adaptation and freezing.<br>• 140k dataset synthesis, curation, and standardization.<br>• Conception and implementation of **Entropy Gating ($\alpha$-Gate)**.<br>• Asymmetric Face Cropping algorithm development.<br>• Hugging Face Spaces deployment & Kaggle asset releases. |
| **K Prudhvi Sai Ram** | S20230010129 | **Frequency & Forensic Diagnostics Lead:**<br>• Haar DWT Multi-Level Frequency Stream design.<br>• Execution of 5 frequency decomposition experiments & 4 ablation studies.<br>• Systematic JPEG Compression Crossover study ($Q=100 \to Q=30$).<br>• 49-Patch Dense Tampering Grid evaluation (IoU / Dice).<br>• Specular glare and latent watermark forensic error analysis. |

---

##  Citation & Academic Use

If this framework or dataset assists your research, please cite our project:

```bibtex
@misc{revanth_prudhvi_deepfake_2026,
  author    = {Dompaka Revanth Kumar and K Prudhvi Sai Ram},
  title     = {A Spatial--Frequency Aware Framework for Robust Deepfake Detection via Entropy-Gated Cross-Attention},
  year      = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Revanth363/deepfake_detection}}
}
```
