# PRISP: Privacy-Safe Few-Shot Personalization via Lightweight Adaptation

<p align="center">
  <b>🎉 Accepted to ACL 2026 Main Conference — <a href="https://aclanthology.org/2026.acl-long.1146/">Oral Presentation</a> 🎉</b>
</p>

<p align="center">
  <a href="https://dohoonkim-ai.github.io/PRISP-page/"><img src="https://img.shields.io/badge/🌐%20Project%20Page-Visit%20Here-blue?style=for-the-badge" alt="Project Page"/></a>
  <a href="https://aclanthology.org/2026.acl-long.1146/"><img src="https://img.shields.io/badge/📄%20Paper-ACL%20Anthology-ED1C24?style=for-the-badge" alt="ACL Anthology"/></a>
  <img src="https://img.shields.io/badge/ACL%202026-Main%20Oral-success?style=for-the-badge" alt="ACL 2026 Main Oral"/>
</p>

Official repository for the **ACL 2026 Main (Oral)** paper:
**["PRISP: Privacy-Safe Few-Shot Personalization via Lightweight Adaptation"](https://aclanthology.org/2026.acl-long.1146/)**

> 👉 **New here? Start with the [Project Page](https://dohoonkim-ai.github.io/PRISP-page/)** for an easy-to-follow overview, visuals, and results before diving into the code.

<p align="center">
  <img src="overall_method.png" alt="PRISP Framework Overview" width="700"/>
</p>

---

## Overview

PRISP is a lightweight, privacy-safe LLM personalization framework designed for realistic deployment conditions:

- **Few-shot**: only a handful of user examples are needed
- **Computationally efficient**: no task-data training; only small modules are optimized per user
- **Privacy-safe**: no cross-user parameter sharing at any stage

PRISP uses a [Text-to-LoRA](https://github.com/SakanaAI/text-to-lora) hypernetwork to generate a task-aware *anchor LoRA* from a natural language task description (Stage 1), then adapts it to each user by training only a lightweight bridge matrix and the LoRA B matrix on the user's few-shot history (Stage 2).

---

## Project Structure

```
PRISP_main/
└── PRISP/                          # Core PRISP code
    ├── scripts/                    # Shell scripts for experiments
    ├── util/                       # Data Loading, Bridge matrix, training... Utility modules
    ├── eval/                       # Evaluation scripts
    ├── prompt/                     # Prompt templates (JSON)
    ├── yml/                        # Conda environment files
    └── text-to-lora/               # Text-to-LoRA hypernetwork (Stage 1)
|
└── overallmethod.png       # PRISP main method illustration

```

---

## Installation

Two separate environments are required.

### Stage 1 — Anchor LoRA Generation (Text-to-LoRA)

```bash
conda env create -f PRISP/yml/text-to-lora.yml
conda activate text-to-lora
```

### Stage 2 — User Personalization (PRISP)

```bash
conda env create -f PRISP/yml/PRISP.yml
conda activate PRISP
```



---

## Data Preparation

PRISP is evaluated on the [LaMP benchmark](https://lamp-benchmark.github.io/).

Download the datasets and place them under `PRISP/data/`:
```
PRISP/data/
├── citation/
├── movie_tagging/
├── product_rating/
├── news_headline/
├── scholarly_title/
└── tweet_paraphrase/
```

We follow the data split structure  used by Per-Pcs (Tan et al., 2024) for LaMP benchmark:

See Appendix A & B of the paper for the exact split details and prompt formats used.

---

## Stage 1: Anchor LoRA Generation (Text-to-LoRA)

Activate the `text-to-lora` environment, then generate task-aware anchor LoRAs from natural language task descriptions.

### Hypernetwork pretraining

For **Qwen3-0.6B**, train a Qwen-0.6B-based hypernetwork from scratch:
```bash

python scripts/train_hyper_recon.py --config configs/<your_config>.yaml
```
Training was conducted on 4× NVIDIA A100 (80 GB) GPUs and took approximately two days.

### Generate anchor LoRAs

```bash

python generate_lamp_loras.py
```



## Stage 2: User-Level Personalization (PRISP)

Activate the `PRISP` environment and run the bridge training script from inside the `PRISP/` directory:

```bash
bash scripts/run_prisp.sh <task_name> [hf_model_path] [lora_ckpt_dir]
```

See per-task hyperparameters from Table 7 of the paper.

---

## Baselines

All baseline scripts are located in `PRISP/baseline/` and run from the `PRISP/` directory.

**Prerequisite for Per-Pcs and PriME — anchor user index :**
Generate anchor user indices using K-means clustering on user embeddings.
Use `anchor_selection/gen_idx.py` from `baseline/anchor_selection/` and place the resulting `.pt` file at:
```
PRISP/anchor_selection/most_active/anchor_user_idx.pt
```

| Baseline | Reference | Script |
|---|---|---|
| NP / RAG / PAG / RAG+PAG | [Salemi et al., 2024](https://arxiv.org/abs/2304.11406) | `bash scripts/run_np_rag_pag.sh <task_name> [hf_model_path]` |
| OPPU | [Tan et al., 2024](https://arxiv.org/abs/2402.04401) | `bash scripts/run_oppu.sh <task_name> [hf_model_path] [lora_ckpt_dir]` |
| Per-Pcs | [Tan et al., 2024](https://github.com/TamSiuhin/Per-Pcs) | `bash scripts/run_perpcs.sh <task_name> [hf_model_path] [anchor_idx_path]` |
| PriME | [Kim et al., 2025](https://github.com/kykim0/PriME) | `bash scripts/run_prime.sh <task_name> [hf_model_path] [anchor_idx_path]` |

---

## Evaluation

Run evaluation from inside `PRISP/`:

```bash

./scripts/evaluate_all_outputs.sh \
    output/<task_name>/prisp/output \
    <task_name> \
    results/<task_name>/
```

Task name to LaMP ID mapping: `citation`→`LaMP_1`, `movie_tagging`→`LaMP_2M`, `product_rating`→`LaMP_3`, `news_headline`→`LaMP_4`, `scholarly_title`→`LaMP_5`, `tweet_paraphrase`→`LaMP_7`.

---

## Main Results

Performance on LaMP benchmark under the **few-shot** setting (Qwen3-0.6B backbone).
All baselines require task-specific training data; PRISP uses **no task data**.

| Method | Shared Params | Task Data | Avg. ↑ |
|---|:---:|:---:|:---:|
| NP | ✗ | ✓ | 0.297 |
| RAG | ✗ | ✓ | 0.331 |
| PAG | ✗ | ✓ | 0.271 |
| RAG+PAG | ✗ | ✓ | 0.332 |
| Per-Pcs | ✓ | ✓ | 0.310 |
| PriME | ✓ | ✓ | 0.323 |
| OPPU | ✗ | ✓ | 0.355 |
| **PRISP (Ours)** | **✗** | **✗** | **0.378** |

See Table 2 and Table 3 in the paper for full per-task results and the full-data setting.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{park-etal-2026-prisp,
    title = "{PRISP}: Privacy-Safe Few-Shot Personalization via Lightweight Adaptation",
    author = "Park, Junho  and
      Kim, Dohoon  and
      Moon, Taesup",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1146/",
    doi = "10.18653/v1/2026.acl-long.1146",
    pages = "24986--25003"
}
```

---

## Acknowledgements

This codebase is built on top of [Per-Pcs](https://github.com/TamSiuhin/Per-Pcs) (Tan et al., 2024), [Text-to-LoRA](https://github.com/SakanaAI/text-to-lora) (Charakorn et al., 2025), [DoMIX](https://github.com/dohoonkim-ai/DoMIX) (Kim et al., 2025), and the [LaMP benchmark](https://lamp-benchmark.github.io/) (Salemi et al., 2024). Thanks for their incredible work!
