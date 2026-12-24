# Human-rationale supervision of definition-conditioned token scores for hate speech detection

Code and aggregate results for the study **Human-Rationale Supervision of Definition-Conditioned Token Scores for Hate Speech Detection: A Controlled Study on HateXplain with RoBERTa-base** (Tao Li, Deshinta Arrova Dewi and Yachao Fu).

## Scope and status

This version (v1.0.0) contains study-specific historical source files and seed-level aggregate results. It does not contain unpublished results from other studies, model weights, individual posts, per-instance predictions, full training logs, or the doctoral project.

The statistical verification script is independently runnable. The historical source collection is for implementation inspection. It is not an end-to-end runnable training or evaluation distribution: the original data-build pipeline, shared infrastructure, and the CTRL-R runtime, development and formal evaluation entry points and dependencies are not included. The exact original V1/V2 software and GPU environment and the original E11 inferential-statistics generator could not be recovered. The new script recomputes statistical summaries; it neither retrains models nor reproduces predictions from raw data.

## Recalculate the reported aggregate results

The verification was run with Python 3.12.16 and SciPy 1.17.0. These versions apply to the new verification script only.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_results.py
```

The script prints summaries corresponding to Tables 4–8 and the separate-threshold overlap means in Section 5.4. The five matched reporting seeds are 101, 211, 307, 401 and 509. The paired tests treat the seed pair as the analysis unit. The original paired t-tests were exploratory and unadjusted across the five metrics. Holm adjustment and exact two-sided Wilcoxon signed-rank tests are separate post hoc sensitivity analyses. Fixed-budget and CTRL-R comparisons are descriptive.

| File | Content |
|---|---|
| results/main.csv | V1/V2 five matched runs each; classification N=1920, rationale overlap N=587 |
| results/ctrl_r.csv | CTRL-R five reporting runs; classification and eligible-positive overlap metrics |
| results/budget.csv | 90 system-by-seed-by-budget summaries; 5%, 10%, 15%, 20%, 30%, 50% of observable words |
| results/length.csv | V1/V2 evidence-length and zero-selection summaries |
| study_config.json | Study settings, partition counts and exact operational definition texts |
| source_manifest.csv | Historical source origin, revision and SHA-256 |
| source_excerpt_manifest.csv | Exact shared function excerpts and line ranges |
| historical/ | Selected historical source and shared-function excerpts; inspect only |
| SOURCE_AVAILABILITY.md | Source availability and known limitations |

## Dataset and training

The original HateXplain dataset can be obtained from [the dataset authors' repository](https://github.com/hate-alert/HateXplain). See the original paper (Mathew et al., AAAI 2021). The RoBERTa-base model and tokenizer are at [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b), pinned to revision e2da8e2f811d1448a5b465c236feacd80ffbac7b.

The experiment deduplicated whitespace-normalized text in source order and retained original partitions; the first occurrence was retained. The majority original class was mapped to hate (1) or offensive/normal (0). Rationale overlap was evaluated on the same 587 eligible ground-truth positive test posts for each run, independently of the prediction. Human rationale majority positions and the enabled instance mask determined eligibility. D1 uses a proxy based on majority target-community votes; no D2/D3 dimension-level labels were available. The paper provides the exact inclusion criteria and training configuration.

V1 and V2 share the architecture and the V2 validation-selected threshold of 0.2. CTRL-R uses a separate rationale head, no operational definition inputs and its own validation-selected threshold (0.4). The training seed-level records for CTRL-R document Python 3.12.3, PyTorch 2.13.0+cu130, CUDA 13.0, Transformers 5.13.0, Tokenizers 0.22.2, NumPy 2.5.4 and NVIDIA L4. CTRL-R evaluation identity records refer to that environment lock; independent evaluation-process snapshots were unavailable. These versions are not asserted for V1/V2.

## Historical sources

The V1/V2 training and evaluation revisions are recorded in source_manifest.csv. The evaluation directory contains the historical evaluator and any differing selected modules; other selected shared modules were byte-identical. The CTRL-R directory contains the original recovered files and selected shared files whose SHA-256 agrees with all five training records. Shared excerpts preserve the original function bodies without distributing the complete files used in other studies. The historical source includes relative paths to research-internal controls and cannot be run without its omitted dependencies. Do not use the source archive to initiate original training or evaluation.

The recovered original post-hoc script at `historical/v1_v2_posthoc/scripts/analyze_sci_paper_01_supplement.py` implements the V1/V2 evidence-length and matched-budget analyses. Its SHA-256 and byte length match the campaign source manifest. It requires controlled per-instance records and original protocol/approval files that are not redistributed. It is included unchanged for inspection. It does not compute the CTRL-R evaluations or the original E11 inferential tests. The independent aggregate verification script at the repository root remains the runnable entry point. See SOURCE_AVAILABILITY.md for the boundaries of the release.

## Citation and release

Use the version-specific archival DOI when available, along with the study citation. See `CITATION.cff` for author names and version.

## Licensing

The authors' and rights holders' authorized source code is released under the [MIT License](LICENSE). The four aggregate result CSV files in `results/` are released under [CC BY 4.0](results/LICENSE.md). Third-party datasets, models and libraries retain their own terms; raw HateXplain posts and annotations, model weights, and third-party materials are not redistributed. Historical directory names and internal identifiers are retained only to preserve provenance; they do not imply release of other studies.
