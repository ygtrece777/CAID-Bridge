# Anonymous offline evaluation of CAID-Bridge

**Custodian copy. No benchmark texts, labels, test scores or contact details are bundled.** This release is an evaluation instrument. The two synthetic examples only check software wiring.

## Before accepting predictions
An independent custodian chooses a new collection and keeps the gold file private. Record the hash of this ZIP and its manifest before inspection. Agree in advance on the populations, sample sizes, cutoffs, exclusion counts and domains. Keep source documents, paraphrases, authors and prompts disjoint across calibration and test. Exclude the original development material. Do not select texts by detector score. Where possible use at least 199 exchangeable calibration humans per domain and substantially larger test groups to estimate tail rates. For separate calibration distributions, use separate runs. Keep the first run, including unfavorable panels. Do not share text or individual predictions with the developer.

## Environment
Use an isolated, network-disabled machine with Python 3.11, a BF16-capable NVIDIA GPU (tested with 8 GB) and the packages in requirements.txt already installed. This archive includes both observer checkpoints. It does not include Python, CUDA, drivers or dependency wheels. Extract to a writable data volume. The runner uses a local runtime folder. From the extracted directory run the following smoke test with new output names.

    python -B integrity.py
    python -B detect.py demo.jsonl smoke.jsonl
    python -B grade.py smoke.jsonl demo_gold.csv smoke_report.json

## Real run
1. Assign random opaque ids and shuffle. File cases.jsonl must contain exactly three UTF-8 string fields per record, id, domain and text. Assign news, other or unknown from source metadata independently of authorship. For a domain-blind evaluation assign unknown for every item. Include any human calibration samples among the unlabeled cases. Collapse whitespace and remove the fixed DX summary prompt as in detect.py. The first 128 tokens without special tokens must be unique and available for every case. Check length eligibility before freezing the collection. Record exclusions. A short or duplicate prefix fails the entire run.
2. Freeze the private gold file (see demo_gold.csv) and record its digest separately. One row per id. Role cal requires human label 0. Test role test uses 0 for human and 1 for generated. Panel is a fixed grouping such as outlet and generator. Both classes must occur per test panel. References are shared within the domain field.
3. In an isolated scoring directory with no gold file, run:

       python -B detect.py cases.jsonl predictions.jsonl

4. Independently record hashes of cases, predictions and receipt **before** joining labels. Hashes check file consistency. They cannot prove independent timing or identity. Store an immutable copy with the custodian. On the grading machine with the same verified release run:

       python -B grade.py predictions.jsonl gold.csv report.json

5. Return the signed aggregate report, protocol, counts of exclusions, run hashes and declared deviations through an agreed private channel. Never include document contents. No publication or upload is required.

## Endpoints
Primary comparison in news is AUROC(D) minus AUROC(S) within each panel, preserving direction. S is the original domain-agnostic detector. D is the change in mean centered fitted log probability minus the full versus local tuning contrast, late minus early (32 of 126 targets early). Policy uses D for known news, S otherwise. All three remain visible. Evaluate S for unknown-domain operation. The optional empirical cutoffs use separate human references, strictly exceeding the j-th largest, j=floor((n+1) times the nominal rate). Null means insufficient calibration. Report achieved FPR and TPR as fractions with counts. AUROC uses half credit for ties. Do not average raw scores across domains. There is no training, online look-up, label ingestion during inference, automatic reversal or target threshold optimization. Floating-point reduction and batch shapes may differ from the staged research implementation. Use only this sealed version for the independent study.

The authors have no access to third-party labels. Neither the demo nor any prior local experiment is a third-party result. No individual determination of misconduct is warranted.
