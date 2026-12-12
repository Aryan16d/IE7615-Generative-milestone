# From Words to Worlds: Text-to-Image Generation
# From Words to Worlds: Text-to-Image Generation

**IE 7615 — Generative AI** · Northeastern University

This project studies how text conditioning drives image generation in latent diffusion models. We build a clean caption–image dataset from COCO 2017, wire the CLIP text encoder into Stable Diffusion by hand, tune classifier-free guidance and the noise schedule, and evaluate the results with FID, KID, Inception Score, CLIPScore and SigLIP.

All notebooks run on **Google Colab** (T4 GPU). Data and model weights live on Google Drive; code and lightweight results live in this repo.

---

## Milestones

| # | Notebook | What it covers |
|---|---|---|
| 1 | [`milestone_1_setup_and_data.ipynb`](notebooks/milestone_1_setup_and_data.ipynb) | Dataset choice, download, caption cleaning, image checks, CLIP filtering, train/val/test split, CLIP text embeddings, SD 1.5 baseline |
| 2 | [`milestone_2_baseline_generation.ipynb`](notebooks/milestone_2_baseline_generation.ipynb) | Manual text-encoder → UNet → VAE loop, conditional vs. unconditional baseline, CLIP vs. BERT, guidance-scale and sampler/step tuning |
| 3 | [`milestone_3_evaluation.ipynb`](notebooks/milestone_3_evaluation.ipynb) | Evaluation design, SD 1.5 vs. SD 2.1-base, FID / KID / IS / CLIPScore / SigLIP, guidance and text-embedding sensitivity, qualitative comparisons |
| 4 | [`milestone_4_final_gallery.ipynb`](notebooks/milestone_4_final_gallery.ipynb) | Final gallery *(in progress)* |

### Milestone 1 — Data and baseline
- **Dataset:** COCO 2017 val (5,000 images, ~5 captions each). Chosen over Flickr30k because it is the right size, easy to download, and standard in text-to-image papers, so results are comparable.
- **Caption cleaning:** normalize text, enforce 5–40 words, remove duplicates, and drop anything the CLIP tokenizer would truncate (77-token limit).
- **Image cleaning:** remove broken, tiny (< 256 px) or extreme-aspect (> 2.5) images; EXIF-fix, convert to RGB, resize and center-crop to 512×512.
- **CLIP filtering (ViT-L/14):** keep the best-matching caption per image and drop the lowest-scoring 10%.
- **80 / 10 / 10 train/val/test split by image**, so the same image never appears in both train and test. Result: **4,462 clean pairs**.
- **Baseline:** Stable Diffusion v1.5 (fp16), PNDM, 50 steps, guidance 7.5, seed 39 on the 5 test prompts.

### Milestone 2 — Conditional generation and tuning
- Rebuilt the diffusion loop manually (tokenizer → CLIP text encoder → UNet with classifier-free guidance → scheduler → VAE decoder) and verified it matches `pipe()`.
- Showed that text drives the image (conditional vs. empty-prompt generations) and that BERT embeddings, despite the same 77×768 shape, are ignored by a UNet trained on CLIP.
- **Guidance sweep:** `w ∈ {1, 3, 5, 7.5, 10, 15}`, picking the smallest `w` within one standard error of the best CLIPScore to avoid oversaturation.
- **Noise schedule sweep:** PNDM, DDIM, DDPM, Euler, Euler a, DPM++ 2M (default vs. Karras sigmas) at 10–50 steps.
- **Chosen setting:** Euler, 20 steps, `w = 5.0`.

### Milestone 3 — Evaluation and analysis
- **Evaluation set A:** 500 random clean pairs (seed 39); captions are the prompts. **Reference set B:** the other 3,962 real images, used for FID/KID.
- **Models compared:** SD 1.5 tuned vs. SD 1.5 default vs. SD 2.1-base (OpenCLIP ViT-H/14 text encoder), 500 images each.
- **Metrics:** FID, KID ×1000, Inception Score, CLIPScore (CLIP ViT-L/14) and SigLIP 2, with confidence intervals and an N-sensitivity check.
- **Sensitivity studies:** guidance scale, and text conditioning (CLIP last layer, penultimate layer, pooled vector only, BERT-base).
- Qualitative side-by-side grids on the fixed test prompts.

---

## Repository structure

```
.
├── notebooks/            # One notebook per milestone
├── prompts/
│   └── test_prompts.txt  # 5 fixed prompts used across all milestones
├── results/
│   ├── dataset_summary.png
│   ├── gallery/          # Final images (M4)
│   ├── logs/
│   │   └── generation_log.csv   # One row per generated image (prompt, seed, model, scheduler, steps, guidance, runtime)
│   ├── metrics/          # Metric tables
│   ├── plots/            # Sweep plots and comparison grids
│   └── samples/          # Generated samples by milestone
├── utils.py              # Shared helpers
├── requirements.txt
└── .gitignore            # Excludes data/, checkpoints, weights and secrets
```

## Test prompts

```
a red double-decker bus driving down a busy city street
two cats sleeping on a blue couch next to a remote control
a plate with a slice of pizza on the left and a fork on the right
a man riding a surfboard on a large wave at sunset
a bowl of oranges and bananas on a wooden kitchen table
```

They cover color binding, counting, spatial relations, lighting and multi-object scenes.

---

## How to run

1. Open a notebook in Google Colab and select a **GPU runtime** (T4 is enough).
2. Run the setup cell. It mounts Google Drive and clones (or pulls) this repo into `/content`.
3. Run Milestone 1 first. It downloads COCO and writes the processed dataset to `MyDrive/t2i/data/processed/` (`pairs_clean.csv`, `captions_all.csv`, `images/`). Later milestones read from there.
4. Colab deletes its copy of the repo when the session ends, so download the `results/` bundle at the end of each notebook and commit it locally.

To use the cleaned data elsewhere:

```python
import pandas as pd
pairs = pd.read_csv("/content/drive/MyDrive/t2i/data/processed/pairs_clean.csv")
train = pairs[pairs.split == "train"]   # columns include image_path, caption, clip_sim
```

### Local install

```bash
pip install -r requirements.txt
```

Main dependencies: PyTorch, 🤗 Diffusers, Transformers, Accelerate, torch-fidelity (FID/KID/IS), pandas and matplotlib.

## Models

| Model | Hugging Face ID | Role |
|---|---|---|
| Stable Diffusion v1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | Main generator |
| Stable Diffusion 2.1-base | `sd2-community/stable-diffusion-2-1-base` | Comparison model (M3) |
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14` | Text encoder, filtering, CLIPScore |
| SigLIP 2 | `google/siglip2-so400m-patch14-384` | Independent alignment metric (M3) |
| BERT-base | `bert-base-uncased` | Text-encoder ablation |

## Reproducibility

- Global seed **39** (evaluation images use seed 39 + i).
- Every generation is logged to `results/logs/generation_log.csv`.
- Data, images and weights are kept out of Git (see `.gitignore`).