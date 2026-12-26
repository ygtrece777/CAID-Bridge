# Experimental code

The default replay starts with the R5 evidence ZIP. Run the preparation command in the root README first. All commands below assume the indicated working directory.

* `analysis.py` recomputes per-sample AUROC, the opening contrast, its controls, paired intervals and calibrated error counts.
* `macro.py` compares equally weighted means. Comparators are chosen by observed mean. The intervals condition on this choice.
* `replay.py` checks score parity with the frozen scorer and summarizes capitalization and lowercasing controls.
* `tables.py` and `plot.py` regenerate the tables and the news figure.
* In `earlier`, run `audit.py`, `verify_counts.py`, `size.py` and `plot.py` in that order. In `earlier/development`, run `analyze.py` then `figure1.py`. The original extraction scripts under `earlier/inference` document historical local paths. They need the original releases and input files. The score-level replay does not use those paths.

## Recompute from the raw DetectRL-X release

In a fresh working copy, restore the 360M models and evidence first. From this directory run:

```
python reconstruct.py PATH/dx256.json ../detector/models/base PATH/falcon-7b private
```

The script matches normalized text digests in the private local manifest and recreates both tokenizations for 768 texts. The original release layout must include the English training partition and the same field order as the export. The raw corpus is not distributed.

For GPU inference set `CAID_MODELS` to the parent of the four checkpoint directories listed in [observers.json](observers.json). Directory names are the final segments of each model identifier. Check the Falcon shard digests against the pinned revisions and store the verification record as `verified.txt` in each verified Falcon directory. The Falcon loader requires that marker. Run `python code/run_sm.py` and `python code/run_falcon.py` from this directory. To analyze newly computed token terms, use a fresh results folder containing only the manifest and human reference file from the evidence ZIP. The analysis script prefers existing terms files for score replay.

The observers use BF16 weights, FP32 log probabilities and double-precision refinement for hard fits. Precision, batch shapes and tokenizer choice can affect scores. The independent evaluator uses the fixed 360M implementation under `detector`. The archived 18 external configurations are matched implementations, and their results need not match the original authors' reference systems.
