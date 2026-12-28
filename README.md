# CAID-Bridge

CAID-Bridge scores a passage for evidence of LLM generation using a frozen base model and its instruction-tuned counterpart. This repository implements the R7 detector described in manuscript revision R7.20.

![CAID-Bridge scoring diagram](reports/method.png)

## Run the detector

Use the SmolLM2-360M [base](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and [instruction](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) checkpoints with their shared tokenizer. Each local model directory should contain the model weights, configuration and tokenizer. The [tested packages](detector/requirements.txt) target Python 3.11 and an NVIDIA GPU with BF16 support.

From the repository root, run the included synthetic example. Supply local paths for both checkpoints.

```powershell
python -B r7/detect.py detector/demo.jsonl predictions.jsonl --base "models/base" --instruct "models/instruct"
```

The input is UTF-8 JSON Lines with a unique string `id` and a `text` string per record. The command normalizes whitespace, removes the benchmark's fixed summarization prompt when present, and scores the first 128 tokens. Shorter passages produce an input error. Each prediction contains the identifier and four continuous scores.

| Score | Interpretation |
|---|---|
| S | Passage evidence from a moment-matched reference, weighted by character coverage |
| T | Mean surprisal of immediately repeating each observed target (Telescope) |
| M | Mean scaled difference between late and early evidence over 56 possible boundaries |
| F | Final score, 2S + T + M. Higher scores favor generation. |

The first two tokens supply context. The remaining 126 are scoring targets. A binary decision requires a separately calibrated cutoff. The coefficients were chosen on development data and held fixed during evaluation. See the [evaluation protocol](r7/protocol.md).

## Results and scope

The primary evaluation covered 864 human–generated pairs across six English DetectRL-X domains and three generators. Each of the 18 cells contributes equally to the mean.

| Method | Mean AUROC (%) | Mean TPR at 5% empirical FPR (%) |
|---|---:|---:|
| Original passage score S | 87.01 | 64.93 |
| Telescope T | 89.86 | 63.31 |
| CAID-Bridge F | 94.20 | 72.34 |

The paired AUROC gain over Telescope was 4.34 percentage points (95% bootstrap interval 3.23 to 5.45). F led on intact news and trailed Telescope on SEO. Shifting the news window by 32 tokens removed the clear average advantage. Calibration across domains and external blind evaluation remain open. The [aggregate results](reports/r7-estimates.csv) include the component controls and uncertainty intervals.

## Reproduction checks

Recombining archived token statistics reproduced the paper scores on all 2,016 evaluation windows within absolute tolerance 1e-10. A separate end-to-end GPU run on the first six archived inputs gave a maximum absolute difference of 0.00043 in F. The public CLI batches input during inference. The published metrics use the archived evaluation pipeline.

## Earlier work

The [R5 instructions](R5.md) describe the original domain-specific policy, offline evaluation and archived analyses. The R7 entry point uses the shared numerical routines in `detector/`. The [model notice](detector/NOTICE) identifies the checkpoint publishers.
