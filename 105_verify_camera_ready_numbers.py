"""
Trace every number in the TAE camera-ready back to the JSON that produces it.

code/53_verify_paper_numbers.py verifies `draft/latex/main.tex`, which is the
long TMLR-format version of this work. The TAE workshop paper is a separate,
shorter document, and its calibration-bridge and selective-prediction tables
were therefore never covered -- exactly as code/README notes. This script
closes that gap for the camera-ready, including the three analyses added in
response to review (Murphy decomposition, ECE bin sweep, placebo control) and
the coverage-aware deployment error count.

Same contract as code/53: a check passes if the formatted value appears
literally in the .tex. As there, this is a document-wide substring search, not
a located-claim match, so a pass means the number appears SOMEWHERE in the
document, not necessarily at the sentence it nominally verifies. Occurrence
counts are printed so a short/common literal cannot silently pass on an
unrelated match.

Two venue modes, because the anonymity requirement inverts between them:

  default        de-anonymized camera-ready. The author block and the real
                 artifact URL must be PRESENT; the anonymous mirror and
                 "Anonymous Author" must be ABSENT.
  --anonymous    double-blind submission. Exactly the reverse.

Getting this backwards is a desk-reject at one venue and a broken link at the
other, so it is checked rather than assumed.

Usage:
    python 105_verify_camera_ready_numbers.py [path/to/main.tex] [--anonymous]
Default path is the camera-ready staging directory.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
# The camera-ready source ships inside this repo, so the default path resolves
# for anyone who clones it. The working-copy path is a fallback for editing
# sessions where the in-repo copy has not been re-synced yet.
IN_REPO_TEX = ROOT / "draft" / "tae_camera_ready" / "main.tex"
WORKING_TEX = (Path.home() / "Downloads" / "SUBMISSIONS" / "CAMERA_READY"
               / "P2_TAE" / "main.tex")

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ANONYMOUS = "--anonymous" in sys.argv[1:]

if ARGS:
    TEX_PATH = Path(ARGS[0])
else:
    TEX_PATH = IN_REPO_TEX if IN_REPO_TEX.exists() else WORKING_TEX
if not TEX_PATH.exists():
    sys.exit(f"camera-ready main.tex not found: {TEX_PATH}")
TEX = TEX_PATH.read_text()

failures = []
checks = 0


def check(label, value, fmt="{:+.4f}"):
    """Assert the formatted value appears literally in the camera-ready .tex.

    `fmt` is either a format string or a callable rendering the value the way
    the document writes it (see `thousands`).
    """
    global checks
    checks += 1
    s = fmt(value) if callable(fmt) else fmt.format(value)
    bare = s.lstrip("+")
    n = TEX.count(s) + (TEX.count(bare) if s.startswith("+") else 0)
    ok = n > 0
    tag = f"  [{n}x -- location not verified]" if ok and n > 1 else ""
    print(f"  {'OK  ' if ok else 'FAIL'}  {label}: {s}{tag}")
    if not ok:
        failures.append(f"{label}: {s} absent from {TEX_PATH.name}")


def check_rounded(label, value, places=3):
    """Assert the value appears at `places` decimals, allowing either
    neighbouring rendering.

    Values landing exactly on a rounding boundary (e.g. a believed risk of
    0.0955 at three decimals) are written half-up by a human but round down
    under Python's float formatting, because the stored double is fractionally
    below the boundary. Accepting both renderings keeps this from reporting a
    spurious failure, while still catching any value that is genuinely wrong
    in the third decimal.
    """
    global checks
    checks += 1
    step = 10.0 ** -places
    cands = {f"{value:.{places}f}", f"{value + step / 2:.{places}f}"}
    hit = sorted(c for c in cands if c in TEX)
    ok = bool(hit)
    shown = hit[0] if ok else "/".join(sorted(cands))
    print(f"  {'OK  ' if ok else 'FAIL'}  {label}: {shown}")
    if not ok:
        failures.append(f"{label}: neither {sorted(cands)} present in {TEX_PATH.name}")


def check_absent(label, s):
    """Fail if a superseded literal survives anywhere in the camera-ready."""
    global checks
    checks += 1
    n = TEX.count(s)
    ok = n == 0
    print(f"  {'OK  ' if ok else 'FAIL'}  absent: {label} ({s!r})"
          f"{'' if ok else f'  -- found {n}x'}")
    if not ok:
        failures.append(f"superseded literal {s!r} still present {n}x")


def thousands(n):
    """LaTeX thousands separator as written in this document: 1{,}082."""
    return f"{round(n):,}".replace(",", "{,}")


rr = json.load(open(R / "reviewer_response_mechanism2.json"))
dep = json.load(open(R / "deployment_error_count_corrected.json"))
bridge = json.load(open(ROOT / "calibration_bridge_mechanism2.json"))
selpred = json.load(open(ROOT / "selective_prediction_consequence.json"))

print(f"\nVerifying {TEX_PATH}\n")

# ── Submitted calibration-bridge table (never covered by code/53) ───────────
print("Calibration bridge, Mechanism 2 (submitted numbers):")
check("brier LEAKY", bridge["brier_leaky_mean"], "{:.4f}")
check("brier CLEAN", bridge["brier_clean_mean"], "{:.4f}")
check("brier gap", bridge["brier_gap_mean"], "{:+.4f}")
check("ece LEAKY", bridge["ece_leaky_mean"], "{:.4f}")
check("ece CLEAN", bridge["ece_clean_mean"], "{:.4f}")
check("ece gap", bridge["ece_gap_mean"], "{:+.4f}")
check("auroc gap = Delta_sel", bridge["auroc_gap_mean"], "{:+.4f}")

# ── Submitted selective-prediction table (never covered by code/53) ─────────
print("\nSelective prediction, Mechanism 2 (submitted numbers):")
for ct, e in selpred["mechanism_2"]["coverage_targets"].items():
    check_rounded(f"  {ct} believed risk", e["believed_risk_mean_from_leaky"])
    check_rounded(f"  {ct} actual risk", e["actual_risk_mean_on_clean"])
    check(f"  {ct} risk violation", e["risk_violation_mean"], "{:+.3f}")

# ── (a) Murphy decomposition, slope, smooth calibration error ──────────────
print("\nMurphy decomposition and binning-free calibration statistics:")
bd = rr["brier_decomposition_at_selected_layer"]
for key, fmt in [("brier_leaky_mean", "{:.4f}"), ("brier_clean_mean", "{:.4f}"),
                 ("reliability_leaky_mean", "{:.4f}"),
                 ("reliability_clean_mean", "{:.4f}"),
                 ("resolution_leaky_mean", "{:.4f}"),
                 ("resolution_clean_mean", "{:.4f}"),
                 ("uncertainty_leaky_mean", "{:.4f}"),
                 ("uncertainty_clean_mean", "{:.4f}")]:
    check(f"  {key}", bd[key], fmt)
for key in ["reliability_gap_clean_minus_leaky", "resolution_gap_leaky_minus_clean"]:
    check(f"  {key}", bd[key]["mean"], "{:+.4f}")
    check(f"  {key} lo", bd[key]["bca_95ci"][0], "{:+.4f}")
    check(f"  {key} hi", bd[key]["bca_95ci"][1], "{:+.4f}")

# Reliability must be established and resolution must NOT be, or the paper's
# core "the effect is calibration, not discrimination" sentence is wrong.
checks += 1
_rel_res_ok = (bd["reliability_gap_clean_minus_leaky"]["excludes_zero"] and
               not bd["resolution_gap_leaky_minus_clean"]["excludes_zero"])
print(f"  {'OK  ' if _rel_res_ok else 'FAIL'}  reliability excludes zero AND "
      f"resolution does not (the calibration-not-discrimination claim)")
if not _rel_res_ok:
    failures.append("reliability/resolution significance pattern no longer "
                    "supports the calibration-not-discrimination claim")

sl = rr["calibration_slope_intercept_at_selected_layer"]
check("  slope LEAKY", sl["slope_leaky_mean"], "{:.4f}")
check("  slope CLEAN", sl["slope_clean_mean"], "{:.4f}")
check("  slope gap", sl["slope_gap_leaky_minus_clean"]["mean"], "{:+.4f}")
check("  intercept LEAKY", sl["intercept_leaky_mean"], "{:.4f}")
check("  intercept CLEAN", sl["intercept_clean_mean"], "{:.4f}")

sce = rr["smooth_calibration_error_at_selected_layer"]
check("  SCE LEAKY", sce["sce_leaky_mean"], "{:.4f}")
check("  SCE CLEAN", sce["sce_clean_mean"], "{:.4f}")
check("  SCE gap", sce["sce_gap_clean_minus_leaky"]["mean"], "{:+.4f}")

# ── (b) ECE bin sensitivity ────────────────────────────────────────────────
print("\nECE bin sensitivity (8 settings):")
sweep = rr["ece_bin_sensitivity_at_selected_layer"]
for name, e in sweep.items():
    check(f"  {name} LEAKY", e["ece_leaky_mean"], "{:.4f}")
    check(f"  {name} CLEAN", e["ece_clean_mean"], "{:.4f}")
    check(f"  {name} gap", e["mean"], "{:+.4f}")

checks += 1
_all_excl = rr["ece_sweep_all_settings_exclude_zero"] and all(
    e["excludes_zero"] for e in sweep.values())
print(f"  {'OK  ' if _all_excl else 'FAIL'}  all 8 binning settings exclude zero")
if not _all_excl:
    failures.append("main.tex claims 8/8 binning settings exclude zero; JSON disagrees")

checks += 1
_gaps = [e["mean"] for e in sweep.values()]
_range_ok = f"{min(_gaps):+.4f}" in TEX and f"{max(_gaps):+.4f}" in TEX
print(f"  {'OK  ' if _range_ok else 'FAIL'}  quoted sweep range matches "
      f"[{min(_gaps):+.4f}, {max(_gaps):+.4f}]")
if not _range_ok:
    failures.append("the ECE sweep range quoted in main.tex is not the JSON's min/max")

# ── (c) Placebo control ────────────────────────────────────────────────────
print("\nPlacebo control:")
pc = rr["placebo_control"]
for metric in ["reliability", "ece_10_width", "smooth_calibration_error",
               "brier", "resolution"]:
    # Table 'Placebo control' is written to 5 decimals; checking at 4 would
    # pass on unrelated 4-decimal matches elsewhere in the document.
    m = pc[metric]
    # The table signs every row so that positive = worse on held-out data. The
    # JSON stores resolution as clean - leaky (positive = better held out), so
    # its row is printed with the sign flipped and the interval ends swapped.
    sg = -1 if metric == "resolution" else 1
    check(f"  {metric} gap@selected", sg * m["gap_at_selected_layer"]["mean"], "{:+.5f}")
    check(f"  {metric} placebo", sg * m["placebo_gap_all_layer_mean"]["mean"], "{:+.5f}")
    inc = m["selection_specific_increment_vs_all_layer_mean"]
    lo, hi = sorted((sg * inc["bca_95ci"][0], sg * inc["bca_95ci"][1]))
    check(f"  {metric} selection-specific", sg * inc["mean"], "{:+.5f}")
    check(f"  {metric} increment lo", lo, "{:+.5f}")
    check(f"  {metric} increment hi", hi, "{:+.5f}")

# The 57%/43% selection-vs-reuse split was WITHDRAWN: the increment does not
# clear its mechanical null (110). Guard the withdrawal rather than the claim.
# The old check here tested for the substrings "57" and "43", which occur all
# over a number-dense paper and so passed regardless -- a weak check guarding
# a claim that has since been retracted.
for _phrase in ["of the calibration gap is selection-specific",
                "is selection-specific and $43",
                "roughly $57\\%$ of the calibration gap"]:
    check_absent(f"withdrawn selection-attribution claim ({_phrase[:38]}...)", _phrase)

checks += 1
_share = pc["reliability"]["share_of_gap_that_is_selection_specific"]
_null_ok = "mechanical null" in TEX
print(f"  {'OK  ' if _null_ok else 'FAIL'}  the placebo share ({_share:.1%}) is presented "
      f"against a mechanical null rather than against zero")
if not _null_ok:
    failures.append("main.tex reports a selection-specific share without the "
                    "mechanical null that qualifies it")

# ── Mechanical null for the selection-specific increment (110) ─────────────
# Content-gated, not venue-gated: a version that REPORTS the null must get its
# numbers right, and a version that does NOT report it must not be making the
# selection-attribution claim the null withdrew. Either is acceptable; keeping
# the claim without the null is not.
mn = json.load(open(R / "calibration_increment_null.json"))
# Gate on the full treatment (the null table), not on the phrase: a short
# version may cite the null and point at the artifact without tabulating it,
# which is honest. What is forbidden is asserting the attribution with no
# mention of the null at all.
REPORTS_NULL = "tab:mechnull" in TEX
if not REPORTS_NULL:
    print("\nMechanical null: not reported in this version -- "
          "checking the withdrawn claim is absent instead")
    checks += 1
    _clean = "selection-specific" not in TEX or "mechanical" in TEX
    print(f"  {'OK  ' if _clean else 'FAIL'}  does not assert a selection-specific "
          f"effect without reporting its mechanical null")
    if not _clean:
        failures.append("this version claims a selection-specific effect but omits "
                        "the mechanical null that withdraws it (see 110)")
print("\nMechanical null (selection-specific increment):" if REPORTS_NULL else "")
for m, e in (mn["metrics"].items() if REPORTS_NULL else []):
    check(f"  {m} observed increment", e["observed_increment"], "{:+.5f}")
    check(f"  {m} null mean", e["null_mean_simulated"], "{:+.5f}")
    check(f"  {m} null CI lo", e["null_ci_95"][0], "{:+.5f}")
    check(f"  {m} null CI hi", e["null_ci_95"][1], "{:+.5f}")

# The paper's central claim: NO increment is above its null. If a rerun ever
# puts one above, the thesis changes and this must fail loudly.
checks += 1
_none_above = all(
    e["observed_increment"] <= e["null_ci_95"][1] for e in mn["metrics"].values())
print(f"  {'OK  ' if _none_above else 'FAIL'}  no calibration increment exceeds the "
      f"upper bound of its own mechanical null")
if not _none_above:
    failures.append("main.tex claims no increment clears its mechanical null; the "
                    "JSON now shows one that does")

# The simulated null must match the closed form, which is the correctness
# check on the null itself.
checks += 1
_cf_ok = all(e["null_closed_form_abs_diff"] < 1e-3 for e in mn["metrics"].values())
print(f"  {'OK  ' if _cf_ok else 'FAIL'}  simulated null matches its closed form "
      f"for every metric")
if not _cf_ok:
    failures.append("the simulated mechanical null no longer matches its closed form")

# B is the identified component; the paper leans on it being established for
# Brier and NOT established for reliability/ECE.
print("\nIdentified component B:" if REPORTS_NULL else "")
for m, e in (mn["metrics"].items() if REPORTS_NULL else []):
    b = e["decomposition"]
    # The prose writes B to 4 decimals; check at the precision it is quoted.
    check(f"  {m} B", b["B_transferred_on_clean_arm"], "{:+.4f}")
checks += 1
_b_ok = (mn["metrics"]["brier"]["decomposition"]["B_excludes_zero"]
         and not mn["metrics"]["reliability"]["decomposition"]["B_excludes_zero"]
         and not mn["metrics"]["ece"]["decomposition"]["B_excludes_zero"])
print(f"  {'OK  ' if _b_ok else 'FAIL'}  B established for Brier, not established for "
      f"reliability or ECE (exactly as claimed)")
if not _b_ok:
    failures.append("main.tex's account of which B components are established no "
                    "longer matches the JSON")

# The negative resolution increment is load-bearing: it is why Brier's 92%
# share is not evidence the effect is mostly selection.
checks += 1
_res_neg = (pc["resolution"]["selection_specific_increment_vs_all_layer_mean"]["mean"] < 0
            and pc["resolution"]["selection_specific_increment_vs_all_layer_mean"]["excludes_zero"])
print(f"  {'OK  ' if _res_neg else 'FAIL'}  resolution's selection-specific "
      f"increment is negative and excludes zero")
if not _res_neg:
    failures.append("main.tex claims a significantly negative resolution increment; "
                    "the JSON no longer shows one")

# ── (d) Coverage-aware deployment error count ──────────────────────────────
print("\nCoverage-aware deployment error count:")
for ct, e in dep["coverage_targets"].items():
    check(f"  {ct} coverage LEAKY", e["achieved_coverage_leaky_mean"], "{:.4f}")
    check(f"  {ct} coverage CLEAN", e["achieved_coverage_clean_mean"], "{:.4f}")
    check(f"  {ct} errors believed", e["errors_per_day_believed"], thousands)
    check(f"  {ct} errors actual", e["errors_per_day_actual"], thousands)
    corr = e["excess_errors_per_day_corrected"]
    check(f"  {ct} excess corrected", corr["mean"], thousands)
    check(f"  {ct} excess corrected lo", corr["bca_95ci"][0], "{:.0f}")
    check(f"  {ct} excess corrected hi", corr["bca_95ci"][1], "{:.0f}")

# The correction is only worth reporting if it actually moves the 30% cell
# across zero; if a rerun changes that, the main text's claim must change too.
checks += 1
_c30 = dep["coverage_targets"]["0.30"]
_flip_ok = (_c30["excess_errors_per_day_corrected"]["bca_95ci"][0] > 0 >=
            _c30["excess_errors_per_day_submitted_estimator"]["bca_95ci"][0])
print(f"  {'OK  ' if _flip_ok else 'FAIL'}  at the 30% target the coverage-aware "
      f"interval excludes zero where the fixed-coverage one does not")
if not _flip_ok:
    failures.append("main.tex claims the 30% cell flips under the coverage-aware "
                    "estimator; the JSON no longer shows that flip")

# 104's achieved CLEAN coverage must reproduce the submitted pipeline's, or the
# two scripts are not measuring the same thing.
print("\nCross-check: 104's coverage vs the submitted selective-prediction run:")
for ct, e in dep["coverage_targets"].items():
    checks += 1
    ref = selpred["mechanism_2"]["coverage_targets"][ct]["actual_coverage_mean_on_clean"]
    ok = abs(e["achieved_coverage_clean_mean"] - ref) < 1e-9
    print(f"  {'OK  ' if ok else 'FAIL'}  {ct}: {e['achieved_coverage_clean_mean']:.6f} "
          f"vs {ref:.6f}")
    if not ok:
        failures.append(f"104's CLEAN coverage at {ct} does not reproduce "
                        f"selective_prediction_consequence.json")

# ── Calibration under regularization (106) ─────────────────────────────────
print("\nCalibration under regularization:")
reg = json.load(open(R / "calibration_under_regularization.json"))
for cfg_name, cfg in reg["by_config"].items():
    for m in ("reliability", "ece"):
        e = cfg["metrics"][m]
        check(f"  {cfg_name} {m} gap", e["gap_at_selected"]["mean"], "{:+.5f}")
        check(f"  {cfg_name} {m} placebo", e["placebo_all_layer_mean"]["mean"], "{:+.5f}")
        ss = e["selection_specific"]
        check(f"  {cfg_name} {m} selection-specific", ss["mean"], "{:+.5f}")
        check(f"  {cfg_name} {m} ss lo", ss["bca_95ci"][0], "{:+.5f}")
        check(f"  {cfg_name} {m} ss hi", ss["bca_95ci"][1], "{:+.5f}")
    r = cfg["risk_violation_at_coverage"]
    check(f"  {cfg_name} risk violation", r["mean"], "{:+.5f}")

# The paper's claim is that regularization does NOT explain the effect. If a
# rerun ever makes an increment lose significance, that sentence must change.
checks += 1
_reg_ok = all(
    cfg["metrics"][m]["selection_specific"]["excludes_zero"]
    for cfg in reg["by_config"].values() for m in ("reliability", "ece"))
print(f"  {'OK  ' if _reg_ok else 'FAIL'}  selection-specific reliability AND ece "
      f"exclude zero in every probe configuration")
if not _reg_ok:
    failures.append("main.tex claims the selection-specific increment survives every "
                    "probe configuration; the JSON no longer shows that")

# And that the SHARE rises rather than falls once the probe cannot interpolate.
checks += 1
_share_shipped = reg["by_config"]["shipped_unscaled_C1.0"]["metrics"]["reliability"]["share_selection_specific"]
_share_reg = reg["by_config"]["scaled_C0.01"]["metrics"]["reliability"]["share_selection_specific"]
_rise_ok = _share_reg > _share_shipped
print(f"  {'OK  ' if _rise_ok else 'FAIL'}  selection share rises under regularization "
      f"({_share_shipped:.1%} -> {_share_reg:.1%})")
if not _rise_ok:
    failures.append("main.tex says the selection share rises under regularization; it does not")

# ── Second model family: the negative replication (108) ────────────────────
print("\nSecond model family (negative replication):")
sf = json.load(open(R / "calibration_second_model_family.json"))
for model, e in sf["by_model"].items():
    check(f"  {model} delta_sel", e["delta_sel_auroc"]["mean"], "{:+.5f}")
    for m in ("reliability", "ece"):
        s = e["metrics"][m]
        check(f"  {model} {m} gap", s["gap_at_selected"]["mean"], "{:+.5f}")
        check(f"  {model} {m} placebo", s["placebo_all_layer_mean"]["mean"], "{:+.5f}")
        check(f"  {model} {m} selection-specific", s["selection_specific"]["mean"], "{:+.5f}")

# The paper reports this as a NEGATIVE result. Guard both halves of it, so the
# claim cannot silently invert: discrimination replicates, calibration does not.
checks += 1
_disc_ok = all(e["delta_sel_auroc"]["excludes_zero"] and e["delta_sel_auroc"]["mean"] > 0
               for e in sf["by_model"].values())
print(f"  {'OK  ' if _disc_ok else 'FAIL'}  Delta_sel positive and established in both families")
if not _disc_ok:
    failures.append("main.tex says discrimination optimism replicates in both model "
                    "families; the JSON no longer shows that")

checks += 1
_calib_neg_ok = all(e["metrics"]["ece"]["selection_specific"]["mean"] < 0
                    for e in sf["by_model"].values())
print(f"  {'OK  ' if _calib_neg_ok else 'FAIL'}  ECE selection-specific increment is "
      f"negative in both families (the reported negative result)")
if not _calib_neg_ok:
    failures.append("main.tex reports a negative cross-harness calibration result; "
                    "the JSON no longer shows a negative ECE increment")

# ── Reliability diagram region statistic (107) ─────────────────────────────
print("\nReliability diagram:")
rd = json.load(open(R / "reliability_diagram.json"))
hc = rd["high_confidence_region"]
# The prose states these as magnitudes below the diagonal ("sits 0.0592
# below"), so compare on absolute value rather than the JSON's signed form.
check("  high-confidence deviation LEAKY", abs(hc["leaky"]["mean_deviation"]), "{:.4f}")
check("  high-confidence deviation CLEAN", abs(hc["clean"]["mean_deviation"]), "{:.4f}")
check("  excess overconfidence",
      abs(hc["excess_overconfidence_clean_minus_leaky"]), "{:.4f}")
checks += 1
_hc_ok = hc["clean"]["mean_deviation"] < hc["leaky"]["mean_deviation"] < 0
print(f"  {'OK  ' if _hc_ok else 'FAIL'}  both arms overconfident in the high-confidence "
      f"region and CLEAN more so")
if not _hc_ok:
    failures.append("main.tex says both arms are overconfident above p=0.8 with CLEAN "
                    "further below the diagonal; the JSON no longer shows that")


# ── Corrected procedure and its size/power (111, 112) ──────────────────────
if ("sec:sizepower" in TEX or "corrected report" in TEX.lower()
        or "tab:corrected" in TEX):
    print("\nCorrected procedure (111/112):")
    sp = json.load(open(R / "estimator_size_power.json"))
    cr = json.load(open(R / "corrected_report.json"))

    # The headline: the practised test is saturated, the corrected one nominal.
    checks += 1
    _prac = sp["summary"]["practised_type_I_error_range"]
    _corr = sp["summary"]["corrected_type_I_error_range"]
    _ok = _prac[0] >= 0.99 and 0.03 <= _corr[0] <= 0.07 and 0.03 <= _corr[1] <= 0.07
    # At tau=0 the practised test's H0 (Delta_sel=0) is false, so its rate is
    # not a type I error; only the corrected test's rate is one. The JSON key
    # predates that correction.
    print(f"  {'OK  ' if _ok else 'FAIL'}  practised test rejects {_prac[0]:.3f}-{_prac[1]:.3f} "
          f"with no transferable quality; corrected test's type I error "
          f"{_corr[0]:.3f}-{_corr[1]:.3f}")
    if not _ok:
        failures.append("the size result main.tex reports no longer holds in the JSON")

    # The paper WITHDREW "Delta_sel is anti-monotone in the effect it
    # measures". What it says now: Delta_sel tracks theta, and theta itself
    # falls with tau because an argmax over well-separated candidates is less
    # lucky. This guards that data pattern, not the withdrawn reading.
    checks += 1
    _k32 = [v for v in sp["results"].values() if v["K"] == 32]
    _k32.sort(key=lambda v: v["tau"])
    _anti = all(a["mean_delta"] >= b["mean_delta"] for a, b in zip(_k32, _k32[1:]))
    _mono_B = all(a["mean_B"] <= b["mean_B"] for a, b in zip(_k32, _k32[1:]))
    print(f"  {'OK  ' if (_anti and _mono_B) else 'FAIL'}  E[Delta_sel] falls and E[B] rises "
          f"as tau grows (theta falls with tau; not the withdrawn anti-monotone reading)")
    if not (_anti and _mono_B):
        failures.append("main.tex says E[Delta_sel] falls with tau because theta "
                        "does; the simulation no longer shows that")

    # B's verdicts on the real harness must match what the paper states.
    for _m, _want in [("auroc", "transfers"), ("brier", "transfers"),
                      ("reliability", "not established"), ("ece", "not established")]:
        checks += 1
        _got = cr["metrics"][_m]["verdict"]
        print(f"  {'OK  ' if _got == _want else 'FAIL'}  B on {_m}: {_got}")
        if _got != _want:
            failures.append(f"main.tex says B on {_m} is '{_want}'; 112 reports '{_got}'")
    for _m in ("auroc", "brier"):
        check(f"  {_m} B t-statistic", cr["metrics"][_m]["B_t"], "{:.2f}")
    # The table itself, cell by cell, at the 4 dp it is printed to.
    for _m in ("auroc", "reliability", "ece", "brier"):
        _v = cr["metrics"][_m]
        for _lab, _x in [("gap@l*", _v["gap_at_selected_mean"]), ("A", _v["A_curse_mean"]),
                         ("B", _v["B_mean"]), ("B lo", _v["B_bca_95ci"][0]),
                         ("B hi", _v["B_bca_95ci"][1])]:
            check(f"  {_m} {_lab}", _x, "{:+.4f}")


# ── Estimator comparison: what the imported corrections cost (113) ────────
if "sec:comparison" in TEX:
    print("\nEstimator comparison (113):")
    ec = json.load(open(R / "estimator_comparison.json"))
    k = ec["summary"]
    checks += 1
    # the honest property is that the direct estimator is unbiased and at
    # least nominal (it is mildly conservative), not exactly 0.95
    _cov = [v["E2_direct_gap"]["ci_coverage"] for v in ec["results"].values()]
    _bias = max(abs(v["E2_direct_gap"]["bias"]) for v in ec["results"].values())
    _ok = (_bias < 1e-3 and min(_cov) >= 0.95
           and not k["delta_sel_is_biased_for_theta"])
    print(f"  {'OK  ' if _ok else 'FAIL'}  direct gap unbiased and covering, and "
          f"Delta_sel NOT biased for theta (the paper's own correction to itself)")
    if not _ok:
        failures.append("main.tex says the estimator was never the problem; 113 "
                        "no longer supports that")
    # the Tweedie coverage failure is the evidence for K2(b); guard it
    checks += 1
    _tw = [v["E3_tweedie_cv_only"]["ci_coverage"] for v in ec["results"].values()]
    _tw_bad = max(_tw) < 0.95
    print(f"  {'OK  ' if _tw_bad else 'FAIL'}  Tweedie never reaches nominal coverage "
          f"in any cell (range {min(_tw):.3f}-{max(_tw):.3f} vs 0.95)")
    if not _tw_bad:
        failures.append("main.tex reports the winner's-curse correction as badly "
                        "under-covering; 113 no longer shows that")

    # Holm across the four B tests must not change any verdict
    cr2 = json.load(open(R / "corrected_report.json"))
    checks += 1
    _h = cr2.get("holm_changes_no_verdict")
    print(f"  {'OK  ' if _h else 'FAIL'}  Holm-Bonferroni changes no verdict in the "
          f"corrected report")
    if not _h:
        failures.append("main.tex says Holm changes no verdict; 112 disagrees")


# ── K1: the size/power mislabelling must never come back ──────────────────
checks += 1
# whitespace-insensitive: LaTeX line breaks hid this phrase from an earlier
# version of this very check, and the claim survived in the introduction.
_flat = " ".join(TEX.split())
_bad = ("type I error of $1" in _flat or "type I error $1$" in _flat
        or "rejection rate there \\emph{is} the type I error" in _flat
        or "anti-monotone in the effect it is read as measuring" in _flat)
print(f"  {'OK  ' if not _bad else 'FAIL'}  the practised test's rejection rate is "
      f"NOT described as a type I error")
if _bad:
    failures.append("main.tex calls the practised test's rejection rate a type I "
                    "error; H0 is false there, so that is a category error")

# ── K3: the fair-interval comparison (114) ────────────────────────────────
if "114" in TEX or "parametric bootstrap" in TEX:
    fi = json.load(open(R / "fair_interval_comparison.json"))
    f = fi["summary"]
    for lab, key in [("direct t", "direct_t_coverage_range"),
                     ("Tweedie naive", "tweedie_naive_range"),
                     ("Tweedie bootstrap", "tweedie_bootstrap_range")]:
        for v in f[key]:
            check(f"  {lab} coverage bound", v, "{:.3f}")
    checks += 1
    _fair = (f["tweedie_bootstrap_range"][1] < 0.95
             and f["direct_t_coverage_range"][0] > 0.95)
    print(f"  {'OK  ' if _fair else 'FAIL'}  under a FAIR interval Tweedie still "
          f"under-covers and the direct estimator does not")
    if not _fair:
        failures.append("main.tex claims the under-coverage survives a fair "
                        "interval; 114 no longer shows that")


# -- Candidate dependence and effective K (115) ---------------------------
if "sec:effectivek" in TEX:
    print("\nCandidate dependence (115):")
    cd = json.load(open(R / "candidate_dependence.json"))
    d, o, v = cd["dependence"], cd["observed"], cd["verdict"]
    check("  mean off-diagonal correlation", d["mean_offdiagonal_correlation"], "{:.3f}")
    check("  mean adjacent correlation", d["mean_adjacent_correlation"], "{:.3f}")
    check("  effective K", d["effective_K"], "{:.2f}")
    check("  observed A", o["A"], "{:.5f}")
    check("  dependent-resample A", cd["resampling_dependent"]["A"]["mean"], "{:.5f}")
    check("  independent-resample A", cd["resampling_independent"]["A"]["mean"], "{:.5f}")
    check("  inflation factor", v["independence_inflation_factor"], "{:.2f}")

    # The claim rests on this asymmetry. If a rerun ever lets the independent
    # model cover the observed curse, the section is wrong.
    checks += 1
    _ok = (v["dependent_ci_covers_observed_A"]
           and not v["independent_ci_covers_observed_A"]
           and not v["kill_criterion_fired"])
    print(f"  {'OK  ' if _ok else 'FAIL'}  dependent model covers the observed curse "
          f"and the independent one does not")
    if not _ok:
        failures.append("main.tex's dependence claim requires the dependent model to "
                        "cover observed A and the independent one not to; 115 no "
                        "longer shows that")

    # Dependence must act on the curse, not on what selection recovers.
    checks += 1
    _bd = cd["resampling_dependent"]["B"]["mean"]
    _bi = cd["resampling_independent"]["B"]["mean"]
    _ratio_B = abs(_bi / _bd) if _bd else float("inf")
    _b_ok = _ratio_B < 1.25 < v["independence_inflation_factor"]
    print(f"  {'OK  ' if _b_ok else 'FAIL'}  B far less sensitive to dependence than A "
          f"(B x{_ratio_B:.2f} vs A x{v['independence_inflation_factor']:.2f})")
    if not _b_ok:
        failures.append("main.tex says dependence acts on the curse and not on B; "
                        "115 no longer shows that separation")


# -- Does the redundancy generalise? (116) --------------------------------
if "tab:keff" in TEX:
    print("\nEffective K across harnesses (116):")
    ek = json.load(open(R / "effective_k_across_harnesses.json"))
    for name, h in ek["harnesses"].items():
        check(f"  {name.split('/')[0].strip()} K_eff", h["effective_K"], "{:.2f}")
    checks += 1
    _ks = [h["effective_K"] for h in ek["harnesses"].values()]
    _ok = max(_ks) < 8 and ek["summary"]["all_far_below_nominal"]
    print(f"  {'OK  ' if _ok else 'FAIL'}  every harness is far below nominal K "
          f"(max K_eff {max(_ks):.2f} of 32)")
    if not _ok:
        failures.append("main.tex claims K_eff never exceeds 5.4 across harnesses; "
                        "116 no longer shows that")


# -- The curse scaling law (117) ------------------------------------------
if "117_curse_scaling" in TEX or "117\\_curse\\_scaling" in TEX:
    print("\nCurse scaling law (117):")
    cs = json.load(open(R / "curse_scaling.json"))
    checks += 1
    _err = cs["equicorrelated_max_relative_error"]
    _ok = _err < 0.02
    print(f"  {'OK  ' if _ok else 'FAIL'}  E[A] = sigma*sqrt(1-rho)*e_K holds under "
          f"equicorrelation (worst relative error {_err:.4f})")
    if not _ok:
        failures.append("main.tex states the equicorrelation law holds to under 1%; "
                        "117 no longer shows that")
    check("  worst relative error (%)", _err * 100, "{:.2f}")

    # The banded case is why the measured inflation is 1.65 and not 2.
    checks += 1
    lo, hi = cs["banded_ratio_range"]
    _b_ok = lo < 0.85 and hi <= 1.01
    print(f"  {'OK  ' if _b_ok else 'FAIL'}  under banding the formula over-predicts "
          f"shrinkage (ratio {lo:.2f}-{hi:.2f})")
    if not _b_ok:
        failures.append("main.tex explains the 1.65x by the formula over-predicting "
                        "under banding; 117 no longer shows that")


# -- K_eff must not be sold as a predictor of the curse --------------------
# It is twice as bad as rho_bar at that job (mean |log ratio| 0.21 vs 0.10).
# An earlier revision asserted the opposite; this guards the correction.
checks += 1
_flat2 = " ".join(TEX.split())
_bad_keff = ("K_{\\text{eff}}, which uses the whole spectrum, tracks it "
             "considerably better") in _flat2
print(f"  {'OK  ' if not _bad_keff else 'FAIL'}  K_eff is described as descriptive, "
      f"not as the better predictor of the curse")
if _bad_keff:
    failures.append("main.tex claims K_eff predicts the curse better than rho_bar; "
                    "117 shows the opposite")

# ── Second model family, corrected test (118) ──────────────────────────────
if "tab:secondfamily-corrected" in TEX:
    print("\nSecond family, corrected report (118):")
    sf = json.load(open(R / "second_family_corrected_report.json"))
    for _mdl, _v in sf["by_model"].items():
        for _m in ("auroc", "reliability", "ece", "brier"):
            _e = _v["metrics"][_m]
            check(f"  {_mdl} {_m} B", _e["B_mean"], "{:+.4f}")
            check(f"  {_mdl} {_m} gap@l*", _e["gap_at_selected_mean"], "{:+.4f}")
            check(f"  {_mdl} {_m} B t", _e["B_t"], "{:.1f}")
            checks += 1
            _ok = _e["verdict"] == "transfers"
            print(f"  {'OK  ' if _ok else 'FAIL'}  {_mdl} {_m}: {_e['verdict']}")
            if not _ok:
                failures.append(f"main.tex says B transfers on {_mdl} {_m}; 118 says {_e['verdict']}")

# ── Noise robustness and re-split dependence (119) ─────────────────────────
if "sec:resplit" in TEX:
    print("\nRobustness and re-splits (119):")
    rb = json.load(open(R / "size_power_robustness.json"))
    _a = rb["part_a"]["summary"]
    for _v in _a["corrected_type_I_error_range"] + _a["practised_rejection_at_tau0_range"]:
        check("  part A range bound", _v, "{:.3f}")
    _c = rb["part_b"]["cells"]
    check("  B naive false-transfer rate (%)", 100 * _c["tau=0.0"]["reject_B_naive_t"], "{:.1f}")
    check("  B corrected false-transfer rate (%)", 100 * _c["tau=0.0"]["reject_B_nadeau_bengio"], "{:.1f}")
    check("  Delta_sel vs zero rate (%)", 100 * _c["tau=0.0"]["reject_delta_sel_vs_zero_naive"], "{:.1f}")
    check("  corrected power, tau=0.1", _c["tau=0.1"]["reject_B_nadeau_bengio"], "{:.2f}")
    check("  corrected power, tau=0.2", _c["tau=0.2"]["reject_B_nadeau_bengio"], "{:.3f}")
    check("  population gain, tau=0.1", _c["tau=0.1"]["population_auroc_gain_of_selected_mean"], "{:.3f}")
    check("  population gain, tau=0.2", _c["tau=0.2"]["population_auroc_gain_of_selected_mean"], "{:.3f}")
    rc = json.load(open(R / "resplit_dependence_correction.json"))
    check("  main B AUROC corrected t", rc["main_harness"]["B"]["auroc"]["nadeau_bengio"]["t"], "{:.2f}")
    checks += 1
    _none = not any(v["nadeau_bengio"]["excludes_zero"]
                    for grp in ("B", "gap_at_selected", "risk_violation")
                    for v in rc["main_harness"][grp].values())
    print(f"  {'OK  ' if _none else 'FAIL'}  nothing on the main harness survives the re-split correction")
    if not _none:
        failures.append("main.tex says nothing on the main harness survives the correction; 121 disagrees")
    for _mdl in ("mistral-7b", "qwen2.5-7b"):
        check(f"  {_mdl} B AUROC corrected t", rc["second_family"]["by_model"][_mdl]["B"]["auroc"]["nadeau_bengio"]["t"], "{:.1f}")

# ── Inference on winners (120) ─────────────────────────────────────────────
if "tab:akm" in TEX:
    print("\nInference on winners (120):")
    ak = json.load(open(R / "inference_on_winners_comparison.json"))["summary"]
    for _v in ak["akm_hybrid"]["coverage_range"]:
        check("  hybrid coverage bound", _v, "{:.2f}")
    check("  naive coverage floor", ak["naive"]["coverage_range"][0], "{:.2f}")
    _dw = ak["direct"]["median_width_range"][0]
    check("  hybrid width ratio max", ak["akm_hybrid"]["median_width_range"][1] / _dw, "{:.1f}")
    check("  conditional width ratio max", ak["akm_conditional"]["median_width_range"][1] / _dw, "{:.1f}")

# withdrawn readings that must not come back, in any phrasing
for _label, _bad in [("second family not read as 'established' against zero", "established in both"),
                     ("winner's-curse correction not dismissed as costing coverage",
                      "Winner's-curse correction buys nothing here")]:
    checks += 1
    _ok = _bad.lower() not in " ".join(TEX.split()).lower()
    print(f"  {'OK  ' if _ok else 'FAIL'}  {_label}")
    if not _ok:
        failures.append(f"withdrawn reading survives: {_bad!r}")

# ── Population level: 25 independent samples (122 on each, 123) ───────────
if "tab:population" in TEX or "sec:population" in TEX:
    print("\nPopulation level (123):")
    pop = json.load(open(R / "population_triviaqa.json"))
    assert pop["n_samples"] == 25, "population result is not the 25-sample run"
    Q = pop["quantities"]
    if "tab:population" in TEX:
        for _m in ("auroc", "brier", "reliability", "ece"):
            for _k in (f"gap_{_m}", f"B_{_m}"):
                check(f"  {_k} mean", Q[_k]["population_mean"], "{:+.4f}")
                for _v in Q[_k]["population_ci_95"]:
                    check(f"  {_k} CI bound", _v, "{:+.4f}")
        for _c in ("30", "50", "70"):
            check(f"  risk_{_c} mean", Q[f"risk_{_c}"]["population_mean"], "{:+.4f}")
            for _v in Q[f"risk_{_c}"]["population_ci_95"]:
                check(f"  risk_{_c} CI bound", _v, "{:+.4f}")
    check("  risk_50 per 100 answered", 100 * Q["risk_50"]["population_mean"], "{:.2f}")
    for _v in Q["risk_50"]["population_ci_95"]:
        check("  risk_50 CI per 100", 100 * _v, "{:.2f}")
    check("  AUROC reuse cost", Q["gap_auroc"]["population_mean"], "{:+.4f}")
    check("  ECE reuse cost", Q["gap_ece"]["population_mean"], "{:+.4f}")
    check("  B on AUROC", Q["B_auroc"]["population_mean"], "{:+.3f}")
    checks += 1
    _all = all(v["population_established"] for v in Q.values())
    print(f"  {'OK  ' if _all else 'FAIL'}  every population quantity is established")
    if not _all:
        failures.append("main.tex says every population interval excludes zero; 123 disagrees")
    checks += 1
    _none = all(Q[k]["share_samples_corrected_established"] == 0
                for k in Q if k.startswith(("gap_", "risk_")))
    print(f"  {'OK  ' if _none else 'FAIL'}  the corrected single-sample test establishes no reuse cost")
    if not _none:
        failures.append("main.tex says the corrected single-sample test never establishes a reuse cost; 123 disagrees")
    sc = json.load(open(R / "population_triviaqa_split_check.json"))
    check("  validation/train min p", min(v["welch_p"] for v in sc.values()), "{:.2f}")
    check("  validation risk_50 per 100", 100 * sc["risk_50"]["validation"][0], "{:.2f}")
    check("  train risk_50 per 100", 100 * sc["risk_50"]["train"][0], "{:.2f}")
    det = json.load(open(R / "triviaqa_extraction_determinism.json"))
    check("  identical-answer share (%)", 100 * det["identical_answer_share"], "{:.1f}")

# ── Population level, second family: Qwen2.5-7B (122, 123, 127) ───────────
if "tab:population-qwen" in TEX:
    print("\nPopulation level, Qwen2.5-7B (123, 127):")
    qp = json.load(open(R / "population_qwen7b_triviaqa.json"))
    assert qp["n_samples"] == 25, "Qwen population result is not the 25-sample run"
    QQ = qp["quantities"]
    for _m in ("auroc", "brier", "reliability", "ece"):
        for _k in (f"gap_{_m}", f"B_{_m}"):
            check(f"  Qwen {_k} mean", QQ[_k]["population_mean"], "{:+.4f}")
            for _v in QQ[_k]["population_ci_95"]:
                check(f"  Qwen {_k} CI bound", _v, "{:+.4f}")
    for _c in ("30", "50", "70"):
        check(f"  Qwen risk_{_c} mean", QQ[f"risk_{_c}"]["population_mean"], "{:+.4f}")
        for _v in QQ[f"risk_{_c}"]["population_ci_95"]:
            check(f"  Qwen risk_{_c} CI bound", _v, "{:+.4f}")
    check("  Qwen risk_50 per 100 answered", 100 * QQ["risk_50"]["population_mean"], "{:.2f}")
    for _v in QQ["risk_50"]["population_ci_95"]:
        check("  Qwen risk_50 CI per 100", 100 * _v, "{:.2f}")
    check("  Qwen B on AUROC", QQ["B_auroc"]["population_mean"], "{:+.3f}")
    for _k in ("gap_auroc", "gap_ece", "risk_50"):
        checks += 1
        _ok = QQ[_k]["population_established"]
        print(f"  {'OK  ' if _ok else 'FAIL'}  Qwen {_k} interval excludes zero (pre-set D4 rule)")
        if not _ok:
            failures.append(f"Qwen {_k}: main.tex says the interval excludes zero; 123 disagrees")
    checks += 1
    _none = all(QQ[k]["share_samples_corrected_established"] == 0
                for k in QQ if k.startswith(("gap_", "risk_")))
    print(f"  {'OK  ' if _none else 'FAIL'}  Qwen: corrected single-sample test establishes no reuse cost")
    if not _none:
        failures.append("Qwen: corrected single-sample test establishes a reuse cost; main.tex says none")
    pr = json.load(open(R / "population_qwen7b_vs_mistral_paired.json"))["quantities"]
    for _k in ("gap_auroc", "gap_ece"):
        check(f"  paired {_k} diff", pr[_k]["paired_diff_mean"], "{:+.4f}")
        for _v in pr[_k]["paired_diff_ci_95"]:
            check(f"  paired {_k} CI bound", _v, "{:+.4f}")
    check("  paired risk_50 diff per 100", 100 * pr["risk_50"]["paired_diff_mean"], "{:+.2f}")
    for _v in pr["risk_50"]["paired_diff_ci_95"]:
        check("  paired risk_50 CI per 100", 100 * _v, "{:+.2f}")

# ── HaluEval replication, reproduced by 122 ────────────────────────────────
if "+0.0112" in TEX:
    print("\nHaluEval replication (122):")
    import numpy as _np
    _h = _np.load(R / "audit_halueval_pool.npz")
    _rows = _np.arange(len(_h["l_star"])); _ls = _h["l_star"]
    _mi = list(map(str, _h["metrics"]))
    for _name, _m in (("Brier", "brier"), ("ECE", "ece")):
        _k = _mi.index(_m)
        _gap = (_h["ho"][:, _k][_rows, _ls] - _h["cv"][:, _k][_rows, _ls]).mean()
        check(f"  HaluEval {_name} reuse gap", _gap, "{:+.4f}")

for _label, _bad in [("the test on B is not called valid without qualification", "valid as it stands"),
                     ("no pointer to the removed architecture table", "across architectures next")]:
    checks += 1
    _ok = _bad not in " ".join(TEX.split())
    print(f"  {'OK  ' if _ok else 'FAIL'}  {_label}")
    if not _ok:
        failures.append(f"stale wording survives: {_bad!r}")

# ── Scope and framing: the concessions the referee forced, kept in place ───
# These are not numerical claims, so nothing downstream catches them if they
# are edited away. They are here because each one was a claim this paper had
# to withdraw or qualify, and prose drifts back toward the stronger version.
print("\nScope and framing guards:")

# Two versions of this paper exist and their prose differs by design: the
# journal version (tmlr.sty) and the de-anonymized workshop camera-ready
# (neurips_2026.sty + \\workshoptitle). Guards written for one must not fire
# against the other, so each is gated on the style file it belongs to.
IS_JOURNAL = "\\usepackage{tmlr}" in TEX
IS_WORKSHOP = "\\workshoptitle" in TEX

for _label, _needed, _why in ([] if not IS_JOURNAL else [
    ("the remedy is conceded as standard practice in the abstract",
     "not claiming to have invented",
     "the abstract must concede the remedy is standard practice, not bury it "
     "in the contributions list"),
    ("the measured quantity is named as optimism where leakage is defined",
     "optimism is the effect",
     "'leakage' names a mechanism this paper does not observe; the definition "
     "must say the measured quantity is optimism"),
]):
    checks += 1
    ok = _needed in " ".join(TEX.split())
    print(f"  {'OK  ' if ok else 'FAIL'}  {_label}")
    if not ok:
        failures.append(_why)

if IS_JOURNAL:
  checks += 1
  # The withdrawal count appeared in three places and disagreed: the abstract
  # and the contributions list enumerated two, the conclusion tallied three.
  # A reviewer who counts will find two, so two is the number everywhere.
  _fl = " ".join(TEX.split())
  _counts = {
      "abstract": "four claims from earlier versions of this work that we withdraw" in _fl,
      "contributions": "and four claims from earlier versions of this work" in _fl,
      "conclusion": "the cost was four withdrawn claims" in _fl,
  }
  _agree = all(_counts.values())
  print(f"  {'OK  ' if _agree else 'FAIL'}  the withdrawal count is four in all three "
        f"places that state it")
  if not _agree:
      failures.append("the withdrawn-claim count disagrees across abstract, "
                      "contributions and conclusion: "
                      + ", ".join(f"{k}={'ok' if v else 'MISSING'}"
                                  for k, v in _counts.items()))

# ── The workshop camera-ready: title, heading and intro must not credit the
#    selection step for what the paper reports as a reuse cost. Its body
#    withdraws the selection attribution explicitly ("we therefore report the
#    gap as a reuse cost and claim no selection-specific calibration effect"),
#    and for a while the title asserted the opposite five pages earlier.
if IS_WORKSHOP:
    _wfl = " ".join(TEX.split())
    for _label, _bad, _why in [
        ("title does not credit selection",
         "Selection-Induced Optimism Can Corrupt Calibration",
         "the workshop title asserts a selection-specific calibration effect "
         "that the same paper withdraws in its own results section"),
        ("section heading does not credit selection",
         "Selection Bias Degrades Selective Prediction",
         "the operational-consequences heading attributes the risk cost to "
         "selection; the paper attributes it to reuse"),
        ("introduction does not credit selection",
         "same selection step also corrupts",
         "the introduction tells the reader the thesis is a selection effect, "
         "which the results section then declines to claim"),
    ]:
        checks += 1
        ok = _bad not in _wfl
        print(f"  {'OK  ' if ok else 'FAIL'}  {_label}")
        if not ok:
            failures.append(_why)

checks += 1
# Reach: this paper audits pinned repositories it ran, not a literature. It
# cannot evidence what the field does, and said so under K2.
_overreach = "the literature it audits" in " ".join(TEX.split())
print(f"  {'OK  ' if not _overreach else 'FAIL'}  scope is the audited code, not "
      f"'the literature it audits'")
if _overreach:
    failures.append("main.tex claims to set a standard for a literature; the "
                    "paper audits pinned repositories and conceded it cannot "
                    "evidence field-wide practice")

# ── BLOCKER: an unfilled anonymous-mirror placeholder would ship a dead URL ─
if ANONYMOUS:
    checks += 1
    _unfilled = "4open.science" in TEX and "-XXXX" in TEX
    print(f"  {'OK  ' if not _unfilled else 'BLOCK'}  the anonymous mirror URL is "
          f"filled in (no '-XXXX' placeholder)")
    if _unfilled:
        failures.append("BLOCKER: the anonymous.4open.science URL still ends in "
                        "'-XXXX'. Create the mirror and substitute the real "
                        "identifier; as it stands reviewers get a 404.")

    # The obvious thing to paste is the mirror from the August workshop round,
    # which UPLOAD_CHECKLIST.md still lists. It is live, and it is a snapshot
    # taken 2026-08-30: it contains scripts 95-102 and none of 103-117, which
    # is every script behind this paper's corrected test, estimator
    # comparison, effective-candidate-count result and scaling law. Pointing
    # reviewers at it would show them an artifact missing the analyses the
    # main claims rest on.
    checks += 1
    _stale = "selection-leakage-calibration-audit-3F1D" in TEX
    print(f"  {'OK  ' if not _stale else 'BLOCK'}  the cited mirror is not the "
          f"stale 2026-08-30 snapshot (3F1D)")
    if _stale:
        failures.append("BLOCKER: the cited mirror is the 3F1D snapshot from "
                        "2026-08-30, which predates scripts 103-117. Create a "
                        "fresh mirror from the current repository.")

# ── The placebo reading, in every phrasing it has had ───────────────────────
# The selection-specific calibration increment was withdrawn (script 110: it
# does not clear its mechanical null). An earlier guard looked for "57\%" and
# so missed "$57.9\%$ of ECE" in the placebo appendix, which went on asserting
# "an established increment" in both versions after the body had withdrawn it.
# Guard the claim's wording, whitespace-insensitively, not one of its numbers.
_pl = " ".join(TEX.split())
for _label, _bad in [
    ("placebo appendix does not call the increment established",
     "increment remains established"),
    ("placebo appendix does not say selection contributes an established increment",
     "established increment on top"),
    ("regularization check does not present the increment's growth as the result",
     "does not shrink under regularization; it grows"),
    ("our estimator is not called by Blasiok et al.'s name for a different one",
     "smooth calibration error"),
]:
    checks += 1
    ok = _bad.lower() not in _pl.lower()
    print(f"  {'OK  ' if ok else 'FAIL'}  {_label}")
    if not ok:
        failures.append(f"withdrawn or misnamed wording survives: {_bad!r}")

# ── Selection credited with the cost, in any phrasing ───────────────────────
# Three sentences survived every earlier guard because each phrased the
# withdrawn attribution differently ("selection steps corrupt calibration",
# "corrupted by the selection step", "the selection step that inflates AUROC
# also makes ..."). Guard the pattern, not the sentence. The one permitted use
# is the quoted narrowing ``selection corrupts calibration'' that the paper
# explicitly rejects.
import re as _re2
_af = " ".join(TEX.split())
_af = _af.replace("narrower than ``selection corrupts calibration''", "")
_attr = _re2.findall(
    r"selection steps? (?:that inflates AUROC also|also corrupts?|corrupts?|degrades?)"
    r"|corrupted by the selection step|selection (?:contributes|corrupts|degrades)",
    _af, flags=_re2.I)
checks += 1
print(f"  {'OK  ' if not _attr else 'FAIL'}  no sentence credits the selection step "
      f"with the measured cost")
if _attr:
    failures.append(f"withdrawn selection attribution survives: {_attr}")

# ── Workshop page budget ────────────────────────────────────────────────────
# TAE camera-ready: "up to 10 content pages (including figures and tables)
# ... References and appendices do not count" (tai-eval.github.io/cfp/, read
# 2026-10-09; the submission limit was 8). Checked on the built PDF, because
# "references start on page N+1" is not the same statement as "nothing but
# references is on page N+1": the Limitations section once spilled 31 words
# past the 8-page line while the first statement held.
WORKSHOP_CONTENT_PAGES = 10
if IS_WORKSHOP:
    _pdf = TEX_PATH.with_suffix(".pdf")
    checks += 1
    if not _pdf.exists():
        print("  FAIL  workshop PDF not built; cannot check the 8-page budget")
        failures.append(f"{_pdf.name} missing; build it before verifying")
    else:
        import re as _re
        from pypdf import PdfReader as _R
        _pages = [" ".join(pg.extract_text().split()) for pg in _R(str(_pdf)).pages]
        _ref = next((i for i, t in enumerate(_pages, 1)
                     if _re.search(r"References [A-Z]", t)), None)
        _spill = []
        if _ref:
            _spill = [w for w in _pages[_ref - 1][:_pages[_ref - 1].find("References")].split()
                      if not w.isdigit()]
        _body = (_ref - 1) + (1 if _spill else 0) if _ref else None
        _ok = _body is not None and _body <= WORKSHOP_CONTENT_PAGES
        print(f"  {'OK  ' if _ok else 'FAIL'}  body is {_body} of "
              f"{WORKSHOP_CONTENT_PAGES} allowed content pages "
              f"(references start p{_ref}, {len(_spill)} body words on that page)")
        if not _ok:
            failures.append(f"workshop body is {_body} content pages; the camera-ready "
                            f"limit is {WORKSHOP_CONTENT_PAGES}")

# ── Superseded literals that must not survive the camera-ready ─────────────
print("\nSuperseded literals:")
check_absent("fixed-coverage excess at 70% (980)", "$980$")
check_absent("fixed-coverage excess at 50% (750)", "$750$")
check_absent("fixed-coverage believed errors", "8{,}960")
check_absent("fixed-coverage actual errors", "9{,}940")
if ANONYMOUS:
    # Double-blind submission: the de-anonymizing strings must not survive and
    # the anonymizing ones must be there.
    #
    # The identity strings are read from the environment rather than written
    # here, following code/91's ANON_AUTHOR/ANON_INSTITUTION convention. A
    # checker of anonymity cannot hard-code the very names it forbids and also
    # ship inside an anonymous archive -- code/91's identity scan flags it, and
    # it is right to.
    _author = os.environ.get("ANON_AUTHOR_LITERAL")
    _inst = os.environ.get("ANON_INSTITUTION_LITERAL")
    _email = os.environ.get("ANON_EMAIL_LITERAL")
    _repo = os.environ.get("ANON_REPO_LITERAL")
    if not any([_author, _inst, _email, _repo]):
        print("  NOTE  identity literals unset; export ANON_AUTHOR_LITERAL, "
              "ANON_INSTITUTION_LITERAL, ANON_EMAIL_LITERAL, ANON_REPO_LITERAL "
              "to run the de-anonymization checks")
    for _label, _needle in [("author name", _author), ("affiliation", _inst),
                            ("author email", _email), ("real artifact URL", _repo)]:
        if _needle:
            check_absent(_label, _needle)
    # The artifact reaches reviewers either through an anonymous mirror or,
    # since 2026-10-10 for the journal version, through the anonymized
    # supplementary archive alone. Either satisfies the requirement; a link to
    # the public, named repository would not.
    checks += 1
    _art = ("anonymous.4open.science" in TEX
            or "anonymized supplementary archive" in " ".join(TEX.split()))
    print(f"  {'OK  ' if _art else 'FAIL'}  artifact reachable without identity "
          f"(anonymous mirror or anonymized supplementary)")
    if not _art:
        failures.append("double-blind submission names no anonymous route to the artifact")
    for label, needle in [("anonymous author block", "Anonymous Author")]:
        checks += 1
        ok = needle in TEX
        print(f"  {'OK  ' if ok else 'FAIL'}  present: {label} ({needle!r})")
        if not ok:
            failures.append(f"double-blind submission is missing {needle!r}")
else:
    check_absent("anonymous artifact URL", "anonymous.4open.science")
    check_absent("anonymous author block", "Anonymous Author")

print(f"\n{checks} checks run, {len(failures)} failures")
for f in failures:
    print("  - " + f)
sys.exit(1 if failures else 0)
