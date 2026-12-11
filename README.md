# PEFT for LLM Reasoning

Parameter-efficient fine-tuning (LoRA and QLoRA) of **Llama 3.1 8B Instruct** and **Microsoft Phi-4 (14B)** for commonsense and science multiple-choice reasoning, benchmarked against zero-shot prompting and a fully fine-tuned **RoBERTa-large** baseline.

Tasks: [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) (CSQA, 5-way) and [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) (OBQA, 4-way, with the supporting science fact provided).

## Highlights

- Fine-tuning only **0.17%** (Llama 3.1 8B) and **0.38%** (Phi-4) of the parameters lifts CSQA accuracy by **+5.7** and **+18.0** points over zero-shot.
- **Phi-4 + LoRA** reaches **84.3% on CSQA** and **95.6% on OBQA**, beating the fully fine-tuned RoBERTa-large baseline by about 14 and 16 points.
- **QLoRA** (4-bit NF4 base weights) matches LoRA to within 0.4 points on every benchmark while cutting base-model memory by about 4x.
- A decoding study shows zero-shot accuracy is best at low temperature (0 to 0.5) and collapses at 2.0, so greedy decoding is used for all fine-tuned evaluations.

## Results

Accuracy (%) on the validation splits (CSQA: 1,221 questions, OBQA: 500 questions; the public test splits are unlabeled).

| Model | Method | Trainable params | CSQA | OBQA |
|---|---|---|---|---|
| RoBERTa-large (355M) | Full fine-tuning, per dataset | 100% | 70.4 | 79.2 |
| Llama 3.1 8B Instruct | Zero-shot (greedy) | 0 | 75.4 | 90.6 |
| Llama 3.1 8B Instruct | LoRA | 13.6M (0.17%) | 81.1 | 93.0 |
| Llama 3.1 8B Instruct | QLoRA (4-bit) | 13.6M (0.17%) | 80.8 | 93.0 |
| Phi-4 (14B) | Zero-shot (greedy) | 0 | 66.3 | 86.8 |
| Phi-4 (14B) | LoRA | 55.7M (0.38%) | **84.3** | **95.6** |
| Phi-4 (14B) | QLoRA (4-bit) | 55.7M (0.38%) | 84.0 | **95.6** |

RoBERTa-large numbers are the best validation epoch (CSQA: 4 epochs, OBQA: 10 epochs). Phi-4 zero-shot on OBQA uses its chat template; on CSQA it uses the raw prompt.

### Effect of sampling temperature (zero-shot)

| Model | Dataset | T = 0 | T = 0.5 | T = 1.0 | T = 2.0 |
|---|---|---|---|---|---|
| Llama 3.1 8B | CSQA | 75.4 | 75.8 | 71.7 | 48.7 |
| Llama 3.1 8B | OBQA | 90.6 | 90.8 | 87.6 | 52.4 |
| Phi-4 | CSQA | 66.3 | 63.1 | 49.2 | 20.4 |
| Phi-4 | OBQA | 86.8 | 80.4 | 74.2 | 46.6 |

## Method

### 1. Baseline: RoBERTa-large for multiple choice
`AutoModelForMultipleChoice` scores each (question, choice) pair; for OBQA the supporting fact is prepended to the question. A custom collator flattens and pads the choices, and a separate model is trained per dataset (lr 2e-5, batch 32, weight decay 0.01).

### 2. Zero-shot LLM evaluation
Each question is formatted as a lettered multiple-choice prompt ending in `The correct answer is:`, and the first generated letter is compared with the gold label. This is swept over temperatures 0, 0.5, 1.0 and 2.0.

### 3. Instruction-style fine-tuning with LoRA / QLoRA
- **Data:** the CSQA and OBQA training sets are converted to prompt + `Answer: <letter>` text, concatenated (14,698 examples) and shuffled, then trained with a causal-LM objective.
- **LoRA:** rank 16, alpha 32, no bias.
  - Llama 3.1: adapters on `q_proj, k_proj, v_proj, o_proj`
  - Phi-4: adapters on `qkv_proj, o_proj, gate_up_proj, down_proj`
- **QLoRA:** base model loaded in 4-bit NF4 with double quantization and bf16 compute, prepared with `prepare_model_for_kbit_training`, and optimized with `paged_adamw_8bit`.
- **Training:** lr 2e-4, 2 to 3 epochs, effective batch size 8 to 32, fp16 mixed precision.

| Run | Epochs | Effective batch | Optimizer | Wall-clock |
|---|---|---|---|---|
| Llama 3.1 8B LoRA | 2 | 16 | AdamW | 22 min |
| Llama 3.1 8B QLoRA | 3 | 8 | paged AdamW 8-bit | 78 min |
| Phi-4 LoRA | 3 | 32 | AdamW | 49 min |
| Phi-4 QLoRA | 3 | 32 | paged AdamW 8-bit | 132 min |

## Repository structure

```
.
├── notebooks/
│   ├── llm_zero_shot_and_peft.ipynb   # Zero-shot eval, temperature sweep, LoRA/QLoRA training and eval for Llama 3.1 and Phi-4
│   └── roberta_baseline.ipynb         # RoBERTa-large multiple-choice baseline on CSQA and OBQA
├── src/
│   └── roberta_baseline/
│       ├── dataloader.py              # Dataset loading and multiple-choice tokenization
│       └── trainer.py                 # Hugging Face Trainer script for the baseline
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/YKS1711/PEFT-for-LLM-Reasoning.git
cd PEFT-for-LLM-Reasoning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Llama 3.1 is a gated model: accept its license on Hugging Face, then
export HF_TOKEN=<your Hugging Face read token>
```

- **LLM experiments:** open `notebooks/llm_zero_shot_and_peft.ipynb` and run the sections in order. Each fine-tuning section saves its LoRA adapter locally (for example `./lora-phi4-csqa-obqa`), and the following evaluation cell reloads it with `PeftModel.from_pretrained`.
- **RoBERTa baseline:** run `notebooks/roberta_baseline.ipynb`, or the script version:
  ```bash
  cd src/roberta_baseline
  python trainer.py                   # trains and evaluates on both CSQA and OBQA
  python trainer.py --datasets obqa   # or a single dataset
  ```

**Hardware:** LoRA on Phi-4 in fp16 needs roughly 40 GB or more of GPU memory (spread across GPUs with `device_map="auto"`). QLoRA brings Llama 3.1 8B within reach of a single 24 GB GPU.

Trained adapters and checkpoints are not stored in this repository because of their size.
