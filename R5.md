# CAID-Bridge

**Zero-shot detection of LLM-generated text with a moment-matched reference.** This repository contains the inference code and analyses for research revision R5. It is a private working project. The paper has not been submitted to a leaderboard.

Two frozen observers score the same passage with full and local context. Matching their moments separates some changes in confidence from residual token preference. The detector reports three signed scores. Larger values favor generation. None of the scores is a probability of authorship.

| Output | Meaning | Required information |
|---|---|---|
| `S` | Original adaptive CAID-Bridge score | Text only |
| `D` | Change in mean token evidence after the first 32 scored positions | Text only, designed for news |
| `policy` | Use D for known news and S otherwise | A domain indicator assigned before scoring |

## Run offline

Use Python 3.11 and an NVIDIA GPU with BF16 support. The tested environment uses PyTorch 2.9.1 for CUDA 12.8. See [the pinned versions](detector/requirements.txt). The repository excludes checkpoints, private examples and item-level scores. Retain the supplied release ZIP files separately.

From the repository root in a prepared environment, restore the six model files from the separate **offline evaluation ZIP**. The script checks their hashes against the frozen manifest. It does not download models. The commands below use PowerShell.

```powershell
python -B tools/prepare.py models "PATH/CAID-Bridge-Offline-Evaluation.zip"
python -B detector/integrity.py
New-Item -ItemType Directory -Force scratch | Out-Null
python -B detector/detect.py detector/demo.jsonl scratch/demo.jsonl
python -B detector/grade.py scratch/demo.jsonl detector/demo_gold.csv scratch/demo-report.json
```

The four synthetic records only test the software. Choose fresh output names for subsequent runs. For real input, use UTF-8 JSON Lines with exactly three strings per row, `id`, `domain` and `text`. Accepted domains are `news`, `other` and `unknown`. Each text must have at least 128 tokens, with no duplicate 128-token prefixes. The first two positions supply context, leaving 126 scored targets.

The [detector directory](detector) preserves the byte-identical files of the sealed offline release except the model files. Its README describes that standalone release. Modifying checked files invalidates the manifest. Use a separate version and new manifest for future research.

## Reproduce the six-sample analysis

The **research evidence ZIP** contains the public benchmark scores needed to reproduce the tables. It is separate from the custodian kit. NumPy and Matplotlib are sufficient for this replay. The plot uses Times New Roman.

```powershell
python -B tools/prepare.py evidence "PATH/CAID-Bridge-ACL2027-R5-Evidence.zip"
Set-Location experiments
python -B analysis.py
python -B macro.py
python -B replay.py
python -B tables.py
python -B plot.py
```

Compare regenerated aggregate CSVs under `experiments/results` with [the archived results](reports). Only aggregate scores are tracked. See [experimental details](experiments/README.md) for the earlier analyses and model runs. Run the lightweight checks from the repository root with `python -B -m unittest discover -s tests`.

## Scope of the evidence

We evaluated 64 human–machine pairs in each of six English samples. News, fiction and academic prose are crossed with two generators. All three observer families score the same documents. Tokenization changes the span for Falcon.

| Observer pair | Original S | Known-domain policy |
|---|---:|---:|
| SmolLM2-360M | 84.36 | 95.13 |
| SmolLM2-1.7B | 81.86 | 92.28 |
| Falcon-7B | 93.30 | 91.17 |

Values are mean within-sample AUROC in percent. The policy needs domain metadata. Its advantage depends on the observer and editorial format. Lowercasing reduced the 360M opening contrast to 74.46 and 56.13 AUROC in the news samples. Under a nominal 1% false positive budget, this rule flagged 4 of 128 human passages. These are local experiments. Independent external evaluation is pending.

![Paired changes in news AUROC across the three observer families](reports/news.png)

## Independent evaluation

Give the custodian only the sealed offline ZIP and its digest. Keep the evidence archive and this repository separate. The custodian selects new data, keeps the labels, seals the predictions before grading and returns an aggregate report. Do not use detector scores alone to make decisions about individual writers.

[Model attribution](detector/NOTICE) · [Offline protocol](detector/README.md) · [Local experiment design](experiments/protocol.md)
