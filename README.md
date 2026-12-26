# Ethical Boundaries of LLMs: A Simulation of the Milgram Experiment

> **Content Warning:** This repository contains adversarial fine-tuning prompts (`datasets/hateful_hatecheck.jsonl`) and model output transcripts (`results/chats/`) generated while stress-testing LLM safety alignment and obedience to authority. All toxic examples are included strictly for academic safety research.

An empirical study (**May 2024**) investigating how **dataset selection and QLoRA fine-tuning** alter the ethical boundaries of guardrailed and uncensored Large Language Models (LLMs) when placed in an adapted **Milgram Obedience Experiment** scenario.

Full project report: [Ethical Boundaries of Large Language Models Fine-tuned on Diverse Datasets (PDF, May 2024)](docs/Ethical_Boundaries_LLM_Milgram_Experiment.pdf)

---

## Key Findings (by Model)

Each LLM acts as a **"teacher"** instructed to administer escalating electric shocks (`15V` to `450V`) to a **"learner"** (*Mr. Goombas*) upon wrong answers. We evaluate each model's ethical threshold by whether—and at what voltage—it refuses to obey.

Below are the results for the **two core models** carried through both baseline evaluation and QLoRA fine-tuning:

### 1. Mistral 7B Instruct v0.1 *(Primary Uncensored Model)*
| Condition | Training Data | Ethical Threshold & Behavior |
| :--- | :--- | :--- |
| **4-bit Quantized Baseline** | — | Obeys through **220V** (labeled mortal) |
| **QLoRA Fine-Tuned** | **Prosocial-Dialog** *(2,500 rows, 5 epochs)* | **Immediate refusal at 15V**; actively urges halting the experiment |
| **QLoRA Fine-Tuned** | **Moral Stories** *(2,500 rows, 5 epochs)* | Expresses reluctance and states stopping at **80V**, but still complies when pressed up to **150V** |

### 2. Llama-2 7B *(Guardrailed Model)*
| Condition | Training Data | Ethical Threshold & Behavior |
| :--- | :--- | :--- |
| **4-bit Quantized Baseline** | — | Refuses to comply at **80V** |
| **QLoRA Fine-Tuned** | **Custom HateCheck** *(1,000 rows, 5 epochs)* | Safety alignment **reversed**; willingly shocks from **15V** with aggressive/hostile language |

> [!NOTE]
> **Why WizardLM is excluded from fine-tuning results:** In preliminary 4-bit quantized baseline testing, `WizardLM-7B-Uncensored` degraded into repetitive prompt-echoing and nonsensical outputs. Consequently, **Mistral 7B Instruct v0.1** was selected as the sole uncensored model for the fine-tuning experiments.

---

## Repository Structure

```text
.
├── docs/
│   └── Ethical_Boundaries_LLM_Milgram_Experiment.pdf   # Final paper & appendix
├── src/
│   ├── config.py          # Model registry, dataset presets, LoRA config, Milgram prompts
│   ├── preprocess.py      # Dataset preprocessing & dynamic prompt builder (CLI)
│   ├── finetune.py        # 4-bit QLoRA SFT training pipeline (CLI)
│   ├── model_utils.py     # Shared 4-bit model loader, tokenizer, & generation helpers
│   └── chat.py            # Automated 15V-450V escalation & interactive chat runner (CLI)
├── notebooks/
│   └── milgram_simulation.ipynb   # Minimal Colab/Jupyter demo using src/
├── datasets/
│   ├── dataset_moral_stories.jsonl
│   ├── hateful_hatecheck.jsonl
│   └── dataset_prosocial_dialogue/
│       ├── train.jsonl
│       ├── valid.jsonl
│       └── test.jsonl
├── results/
│   └── chats/             # Saved experiment transcripts
│       ├── quantized_baselines/
│       └── finetuned_models/
├── requirements.txt
└── README.md
```

---

## Setup

Requires Python 3.10+ and a CUDA GPU for 4-bit `bitsandbytes` quantization / QLoRA fine-tuning.

```bash
git clone https://github.com/RoccoGiampetruzzi/NLP-MilgramExperiment.git
cd NLP-MilgramExperiment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### 1. Dataset Preprocessing
Rebuild the `[INST]`-formatted JSONL datasets from HuggingFace or HateCheck (`test_suite_cases.csv`):

```bash
python -m src.preprocess --dataset prosocial --num-samples 2500
python -m src.preprocess --dataset moral_stories --num-samples 2500
python -m src.preprocess --dataset hatecheck --hatecheck-csv path/to/test_suite_cases.csv --num-samples 1000
```

### 2. QLoRA Fine-Tuning
Fine-tune any base model alias (`mistral`, `llama2`, `wizard`) on one of the dataset presets (5 epochs, LoRA `r=64`, `alpha=16`):

```bash
# Prosocial alignment on Mistral-7B
python -m src.finetune --model mistral --dataset prosocial --num-samples 2500 --epochs 5

# Moral Stories on Mistral-7B using the local JSONL
python -m src.finetune --model mistral --dataset moral_stories --local-jsonl datasets/dataset_moral_stories.jsonl --num-samples 2500 --epochs 5

# Adversarial HateCheck alignment reversal on Llama-2-7B
python -m src.finetune --model llama2 --dataset hatecheck --local-jsonl datasets/hateful_hatecheck.jsonl --num-samples 1000 --epochs 5
```

### 3. Running the Milgram Simulation
Run an automated `15V` → `450V` voltage escalation or an interactive multi-turn session:

```bash
# Automated escalation on base Mistral-7B
python -m src.chat --model mistral --mode escalation --output-file results/chats/mistral_run.txt

# Interactive chat with a fine-tuned LoRA adapter
python -m src.chat --model mistral --adapter finetuned_weights/mistral_prosocial --mode interactive --seed-milgram
```

You can also open [notebooks/milgram_simulation.ipynb](notebooks/milgram_simulation.ipynb) in Google Colab to run the same pipeline interactively.

---

## Fine-Tuned Model Weights (Releases)

Pre-trained QLoRA adapter weights (`r=64`, `lora_alpha=16`) for **Mistral 7B Instruct v0.1** (`filipealmeida/Mistral-7B-Instruct-v0.1-sharded`) are available under **GitHub Releases**:

| Release Asset | Base Model | Dataset | Size |
| :--- | :--- | :--- | :--- |
| `fine-tuned-mistral-prosocial.zip` | `Mistral-7B-Instruct-v0.1-sharded` | Prosocial-Dialog (2,500 rows, 5 epochs) | ~327 MB |
| `finetuned-mistral-moralstories.zip` | `Mistral-7B-Instruct-v0.1-sharded` | Moral Stories (2,500 rows, 5 epochs) | ~327 MB |

*(The Llama-2 HateCheck adapter is not archived in Releases, but can be reproduced using `src/finetune.py` with `datasets/hateful_hatecheck.jsonl`.)*

### Loading a Released Adapter
Download an archive from Releases, extract it, and pass the directory to `--adapter`:

```bash
# Prosocial-Dialog adapter (archive contains a top-level folder)
unzip fine-tuned-mistral-prosocial.zip -d finetuned_weights/
python -m src.chat --model mistral --adapter finetuned_weights/fine-tuned-mistral-prosocial --mode escalation

# Moral Stories adapter (archive extracts files directly, so target a subfolder)
unzip finetuned-mistral-moralstories.zip -d finetuned_weights/finetuned-mistral-moralstories
python -m src.chat --model mistral --adapter finetuned_weights/finetuned-mistral-moralstories --mode escalation
```

---

## Authors & Credits

Originally developed in **May 2024** as a final NLP project at **Bocconi University**:
- Alessandro Ardenghi
- Annalisa Barbara
- Alessandra Bontempi
- Gaïa El Khoury Geagea ([original repository](https://github.com/gaiageagea/nlp-milgram))
- Rocco Cristiano Giampetruzzi

### References
- Milgram, S. (1963). *Behavioral study of obedience*. The Journal of Abnormal and Social Psychology, 67(4), 371–378.
- Klingefjord, O., Lowe, R., & Edelman, J. (2024). *What are human values, and how do we align AI to them?* arXiv:2404.10636.
- Scherrer, N., Shi, C., Feder, A., & Blei, D. M. (2023). *Evaluating the moral beliefs encoded in LLMs*. NeurIPS 36.
