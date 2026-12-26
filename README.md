# Supplementary artifact

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23624980.svg)](https://doi.org/10.5281/zenodo.23624980) [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23624982.svg)](https://doi.org/10.5281/zenodo.23624982)

**Extended version.** This code also backs *Fit Here, Report There: Optimism from Reused Selection Data in Hidden-State Hallucination Probes and Their Separability Ceilings* (preprint, December 2026, [doi:10.5281/zenodo.25339896](https://doi.org/10.5281/zenodo.25339896)), which extends the workshop paper below.

Paper: *Data Reuse, Not Selection: A Code-Verified Audit of Optimism in Hidden-State Hallucination-Detection Pipelines* — accepted at the NeurIPS 2026 Workshop on Trustworthy AI Evaluation. Preprint: https://doi.org/10.5281/zenodo.23624980


Code, result files, and reproduction map for the accompanying submission.

Entry points:
- `REPRODUCE.md` — copy-pasteable command sequence and per-claim script-to-result map.
- `code/53_verify_paper_numbers.py` — re-checks the severity, mechanism and
  severity-relationship numbers against the shipped result JSONs (558 checks).
  It does **not** cover the calibration-bridge or selective-prediction tables;
  those are produced by `95`–`97` and are checkable directly against their JSONs.
- `PROVENANCE_LOG.md` — per-number correction history.
- `EXTENDED_TECHNICAL_DETAIL.md` — derivations and factorial tables.
- Top-level scripts `95_…py` to `127_…py` — the later analyses (calibration bridge, selective prediction, null and power checks, the population study). They stay at the top level because `REPRODUCE.md` and the papers cite them by these paths; earlier scripts are in `code/`.

## Which paper this archive accompanies

`draft/latex/main.tex` in this archive is **not** the submitted paper. It is the
earlier full-length draft, titled *Severity Is a Property of Mechanism, Metric,
and Control*, which covers five mechanisms across roughly 3{,}800 lines. The
submission compresses that material to one mechanism and retitles it *Data
Reuse, Not Selection*. Where the two differ, **the submitted paper is
authoritative**; the draft is included because it carries the per-mechanism
detail the submission had to cut, and because the result files here were
produced for it.

The draft is consistent with the corrected analysis -- it reports
`\Delta_{\text{sel}}=+0.0255` together with the mechanical null that places
that value *below* the null interval, which is the reading the submission
keeps. It does not contain any of the claims later withdrawn.

The only GPU-dependent step is shipped as a cached array; every check runs on CPU.

## Second model family at population level (Qwen2.5-7B)

The population study was repeated with Qwen2.5-7B-Instruct on the same 25
samples of 700 TriviaQA questions (same instruction text in Qwen's chat
template, greedy decoding, 32-token limit, identical label rule; 28 layers).

- `kaggle_runs/triviaqa-qwen7b/` — the extraction kernel (question ids embedded).
- `kaggle_runs/run_population_pipeline_qwen7b.sh` — download, audit (`122`), population (`123`), paired comparison (`127`).
- `results/audit_qwen7b_triviaqa_{0..24}.npz`, `results/population_qwen7b_triviaqa.json` — per-sample audits and the population table.
- `results/triviaqa_qwen7b_answers.json.gz`, `results/triviaqa_qwen7b_kaggle_meta.json` — every generated answer with its label, and the run metadata.
- `127_cross_family_paired.py` → `results/population_qwen7b_vs_mistral_paired.json` — checks the two families saw identical questions, then the paired Qwen − Mistral differences (a comparison not planned before the run).

Hidden-state shards (about 3 GB) are not shipped; re-run the kernel to regenerate them.

## Citation

```bibtex
@misc{vijayarao2026datareuse,
  title  = {Data Reuse, Not Selection: A Code-Verified Audit of Optimism in Hidden-State Hallucination-Detection Pipelines},
  author = {Vijayarao, Lakshmi Chakradhar},
  year   = {2026},
  note   = {NeurIPS 2026 Workshop on Trustworthy AI Evaluation},
  doi    = {10.5281/zenodo.23624980}
}
```
