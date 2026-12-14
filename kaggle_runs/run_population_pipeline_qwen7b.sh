#!/usr/bin/env bash
# Second model family at population level (Qwen2.5-7B). After the Kaggle run:
# download, run the unchanged Mechanism-2 audit (122) on each shard, then the
# population analysis (123) and the paired cross-family comparison (127).
# The kernel embeds the 25x700 question ids of the Mistral samples
# (results/triviaqa_independent_samples.json), so no deduplication (124) is needed.
# Each step is idempotent: re-running resumes where it stopped.
set -euo pipefail
ART="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA:-$ART/../triviaqa_qwen7b_output}"
mkdir -p "$DATA"
if [ ! -f "$DATA/shard_24.npz" ]; then
  kaggle kernels output <your-username>/p2-triviaqa-qwen7b -p "$DATA"
fi
cd "$ART"
for k in $(seq 0 24); do
  kk=$(printf "%02d" $k)
  [ -f "results/audit_qwen7b_triviaqa_$k.npz" ] && continue
  python3 122_audit_on_cache.py "$DATA/shard_$kk.npz" "qwen7b_triviaqa_$k" 50 8 2>&1 | grep -v -i warn | tail -1
done
python3 123_population_from_independent_samples.py qwen7b_triviaqa 25
python3 127_cross_family_paired.py
