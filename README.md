# PEFT-SLM

Open-source toolkit for **parameter-efficient fine-tuning (PEFT)** of small language models on **consumer GPUs**: training, benchmark evaluation, and systems profiling.

Supports **LoRA, QLoRA, DoRA, PiSSA, LoftQ, and AdaLoRA** on Qwen2.5 and Llama-3 instruct checkpoints, plus **PiDoRA / Q-PiDoRA** (below).

## Features

- **Training** — TRL `SFTTrainer` + Hugging Face PEFT (ChatML formatting for MetaMathQA)
- **Evaluation** — greedy GSM8K / MATH exact-match scoring
- **Profiling** — peak VRAM, tokens/s, estimated Wh/10k tokens
- **Configs** — YAML stacks per method (`configs/methods/`) and model (`configs/models/`)

## Quick start

```bash
git clone https://github.com/KanakMalpani/PEFT.git
cd PEFT
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements.txt

# Optional: FlashAttention-2
# pip install flash-attn --no-build-isolation
```

### Train (example: PiSSA on Qwen2.5-1.5B, seed 42)

```bash
python scripts/run_train.py --method pissa --model qwen2.5-1.5b --seed 42
```

Output: `outputs/qwen2.5-1.5b_pissa_seed42/`

## PiDoRA / Q-PiDoRA

PiDoRA (Principal Directional Weight-Decomposed Low-Rank Adaptation) composes
PiSSA's truncated-SVD initialization with DoRA's magnitude-direction
decomposition. Per targeted linear layer, the pretrained weight is split as
`W0 = U_p Sigma_p V_p^T + W_res`; the residual `W_res` is frozen, the magnitude
vector `m_j = ||[W0]_{.,j}||` and the factors
`B0 = U_p (Sigma_p/gamma)^{1/2}`, `A0 = (Sigma_p/gamma)^{1/2} V_p^T` are
trainable, and the forward pass is `W' = m * (V / ||V||_c)` with
`V = W_res + gamma * B @ A`. At initialization `W' == W0` exactly.
Q-PiDoRA additionally stores the frozen residual in NF4 (double-quantized
scales) while `m`, `B`, `A` stay in BF16.

Implemented in `peft_slm/pidora.py` (PyTorch-only core, CPU-tested in
`tests/test_pidora.py`) and wired into the training stack:

```bash
python scripts/run_train.py --method pidora  --model qwen2.5-1.5b --seed 42
python scripts/run_train.py --method qpidora --model qwen2.5-7b   --seed 42
```

Output: `outputs/<model>_<method>_seed<seed>/` — plus a `merged/` subfolder
with the PiDoRA layers folded into plain linear layers, which is what the
evaluator loads:

```bash
python peft_slm/evaluate.py --model_path outputs/qwen2.5-1.5b_pidora_seed42 --output_json eval.json
```

Paper statistics (Welch t-tests + Holm-Bonferroni, companion 15-pair family
and PiDoRA 6-pair family) and figures can be regenerated with:

```bash
python scripts/gen_holm_table.py        # writes outputs/stats/*.tex
python scripts/paper/generate_figures.py
```

### Train three seeds (reproducibility protocol)

```bash
python scripts/run_train.py --method lora --model qwen2.5-1.5b --all_seeds
```

### Evaluate GSM8K + MATH

```bash
python peft_slm/evaluate.py --model_path outputs/qwen2.5-1.5b_pissa_seed42 --output_json eval.json
```

### Profile VRAM / throughput / energy

```bash
python peft_slm/profile.py --config configs/default.yaml --peft_method lora
python peft_slm/profile.py --config configs/methods/qlora.yaml
```

Windows: `scripts\profile_consumer_gpu.bat`

## Repository layout

```
PEFT/
├── configs/
│   ├── default.yaml
│   ├── methods/     # lora, qlora, dora, pissa, loftq, adalora, pidora, qpidora
│   └── models/      # qwen2.5-1.5b, qwen2.5-7b, llama3-8b
├── peft_slm/        # train, evaluate, profile, data, prompts
├── scripts/         # run_train, run_eval_batch, profile helpers
└── tests/
```

## Default hyperparameters (`configs/default.yaml`)

| Setting | Value |
|--------|--------|
| Learning rate | `2e-4` |
| Scheduler | cosine, 3% warmup |
| Rank / alpha | 16 / 32 |
| Target modules | all linear (attn + FFN) |
| Effective batch | 128 (micro 2 × accum 64) |
| Sequence length | 2048 |
| Epochs | 3 |
| Seeds | 42, 123, 456 |

## Hardware notes

- **8 GB GPU (e.g. RTX 4060)** — 1.5B LoRA/QLoRA; set `gpu_tdp_watts: 115` for energy estimates
- **24 GB GPU (e.g. RTX 4090)** — 7B/8B QLoRA; set `gpu_tdp_watts: 450`
- 7B+ BF16 LoRA often OOM on 24 GB; use QLoRA configs

## Contributing

Issues and pull requests welcome. Please do not commit model weights, private data, or unrelated documents.

## License

Apache 2.0 — see [LICENSE](LICENSE).
