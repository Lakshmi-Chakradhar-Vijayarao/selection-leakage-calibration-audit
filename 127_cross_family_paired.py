"""Paired comparison of the population reuse cost between model families.

Mistral-7B (population_triviaqa.json) and Qwen2.5-7B
(population_qwen7b_triviaqa.json) were audited on the same 25 samples of 700
TriviaQA questions. This script first checks that sample k holds the same
question ids in both runs (Mistral: triviaqa_independent_samples.json; Qwen:
triviaqa_qwen7b_answers.json.gz), then gives, for every quantity, the mean
per-sample difference Qwen - Mistral with a 95% t-interval over the 25 paired
differences. This comparison was not planned before the Qwen run; the paper
labels it as such.

    python3 127_cross_family_paired.py
"""
import gzip, json
from pathlib import Path
import numpy as np
from scipy import stats

R = Path(__file__).resolve().parent / "results"
samples = json.load(open(R / "triviaqa_independent_samples.json"))["samples"]
answers = json.load(gzip.open(R / "triviaqa_qwen7b_answers.json.gz", "rt"))
for s in samples:
    q = [a["qid"] for a in answers if a["sample"] == s["sample"]]
    assert q == list(s["qids"]), f"sample {s['sample']}: question ids differ between families"
print(f"{len(samples)} samples: identical question ids, same order, in both families")

M = json.load(open(R / "population_triviaqa.json"))["quantities"]
Q = json.load(open(R / "population_qwen7b_triviaqa.json"))["quantities"]
out = {"n_pairs": len(samples), "note": "Qwen2.5-7B minus Mistral-7B, paired by sample; post hoc", "quantities": {}}
print(f"{'quantity':16s} {'Qwen':>9s} {'Mistral':>9s} {'diff':>9s}   95% CI (paired)")
for k in Q:
    d = np.array(Q[k]["sample_means"]) - np.array(M[k]["sample_means"])
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    ci = [float(d.mean() - h), float(d.mean() + h)]
    out["quantities"][k] = {"qwen_mean": float(np.mean(Q[k]["sample_means"])),
                            "mistral_mean": float(np.mean(M[k]["sample_means"])),
                            "paired_diff_mean": float(d.mean()), "paired_diff_ci_95": ci,
                            "excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}
    print(f"{k:16s} {np.mean(Q[k]['sample_means']):+9.4f} {np.mean(M[k]['sample_means']):+9.4f} "
          f"{d.mean():+9.4f}   [{ci[0]:+.4f}, {ci[1]:+.4f}]")
json.dump(out, open(R / "population_qwen7b_vs_mistral_paired.json", "w"), indent=1)
print("Saved:", R / "population_qwen7b_vs_mistral_paired.json")
