"""Analyze Track 1 (live_binary_*.json) and Track 2 (live_freeform_*.jsonl) and generate live_summary.md."""

import argparse
import difflib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import answer_level_benchmark as bench  # noqa: E402
from src.config import EXPERIMENTS_RESULTS_DIR  # noqa: E402

RES_DIR = Path(EXPERIMENTS_RESULTS_DIR)
VERIFIER_STATES = ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE")


def claim_state(cv: Dict[str, Any], support_threshold: float = 0.50, refute_threshold: float = 0.45) -> str:
    """Maps a single claim verification record to its risk-policy state without touching risk_scoring.py."""
    from src.risk_scoring import assess_claim_risk
    return assess_claim_risk(cv, support_threshold=support_threshold, refute_threshold=refute_threshold)["category"]


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


def match_claims(
    initial_verifs: List[Dict[str, Any]],
    final_verifs: List[Dict[str, Any]],
    threshold: float = 0.35,
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any], float]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Greedy bipartite matching between original and revised claims using combined SequenceMatcher & Jaccard overlap.

    Returns:
        matched: list of (orig_cv, rev_cv, similarity)
        unmatched_orig: list of orig_cv not matched (removed/dropped in revision)
        unmatched_rev: list of rev_cv not matched (newly added in revision)
    """
    if not initial_verifs or not final_verifs:
        return [], list(initial_verifs), list(final_verifs)

    pairs = []
    for i, oc in enumerate(initial_verifs):
        ot = oc.get("claim_text", "")
        ow = _tokens(ot)
        for j, fc in enumerate(final_verifs):
            ft = fc.get("claim_text", "")
            fw = _tokens(ft)
            seq = difflib.SequenceMatcher(None, ot.lower(), ft.lower()).ratio()
            jacc = (len(ow & fw) / len(ow | fw)) if (ow or fw) else 0.0
            sim = max(seq, jacc)
            if sim >= threshold:
                pairs.append((sim, i, j))

    pairs.sort(key=lambda x: x[0], reverse=True)
    used_i, used_j = set(), set()
    matched = []
    for sim, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matched.append((initial_verifs[i], final_verifs[j], round(sim, 3)))

    unmatched_orig = [c for i, c in enumerate(initial_verifs) if i not in used_i]
    unmatched_rev = [c for j, c in enumerate(final_verifs) if j not in used_j]
    return matched, unmatched_orig, unmatched_rev


def classify_transition(before_state: str, after_state: str) -> str:
    if before_state == after_state:
        return "unchanged"
    if before_state in ("CONTRADICTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE") and after_state == "SUPPORTED":
        return "improved"
    if before_state == "SUPPORTED" and after_state in ("CONTRADICTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE"):
        return "degraded"
    return "lateral"


def bootstrap_ci_metric(rows: List[Dict[str, Any]], fn, n_boot: int = 1000, seed: int = 0) -> Optional[List[float]]:
    if len(rows) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    n = len(rows)
    for _ in range(n_boot):
        sample = [rows[int(i)] for i in rng.integers(0, n, n)]
        v = fn(sample)
        if v is not None and not np.isnan(v):
            vals.append(float(v))
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def analyze_track1(binary_json_path: Path) -> Dict[str, Any]:
    data = json.loads(binary_json_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    arm_stats = {}
    for arm in bench.ARM_ORDER:
        summary = bench.arm_summary(rows, arm)
        if summary["n"] == 0:
            continue
        acc_ci = bootstrap_ci_metric(rows, lambda rs, a=arm: bench.arm_summary(rs, a)["accuracy_overall"])
        hal_ci = bootstrap_ci_metric(rows, lambda rs, a=arm: bench.arm_summary(rs, a)["hallucination_rate_overall"])
        ece_val = bench.ece(rows, arm) if arm != "D2" else None
        ece_ci = bootstrap_ci_metric(rows, lambda rs, a=arm: bench.ece(rs, a)) if arm != "D2" else None

        mit = None
        if arm != "A":
            pm = bench.paired_mitigation(rows, "A", arm)
            def _mit(rs, a=arm):
                paired = [r for r in rs if bench._verdict(r, "A") is not None and bench._verdict(r, a) is not None]
                fx = sum(bench._is_wrong(r, "A") is True and bench._verdict(r, a) == r["gold"] for r in paired)
                br = sum(bench._verdict(r, "A") == r["gold"] and bench._is_wrong(r, a) is True for r in paired)
                return fx, br, fx - br
            mit = {
                **pm,
                "fixed_ci95": bootstrap_ci_metric(rows, lambda rs, a=arm: _mit(rs, a)[0]),
                "broken_ci95": bootstrap_ci_metric(rows, lambda rs, a=arm: _mit(rs, a)[1]),
                "net_fixed_ci95": bootstrap_ci_metric(rows, lambda rs, a=arm: _mit(rs, a)[2]),
            }

        arm_stats[arm] = {
            **summary,
            "accuracy_ci95": acc_ci,
            "hallucination_rate_ci95": hal_ci,
            "ece": ece_val,
            "ece_ci95": ece_ci,
            "mitigation_vs_A": mit,
        }

    return {
        "model_id": data.get("model_id"),
        "n_rows": len(rows),
        "live_calls_this_run": data.get("live_calls_this_run"),
        "failures": data.get("failures", []),
        "stopped_early": data.get("stopped_early"),
        "arms": arm_stats,
        "detection_of_A_errors": data.get("detection_of_A_errors", {}),
    }


def analyze_track2(jsonl_path: Path) -> Dict[str, Any]:
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    transition_matrix = {s1: {s2: 0 for s2 in VERIFIER_STATES} for s1 in VERIFIER_STATES}
    transition_counts = Counter()
    unmatched_orig_total = 0
    unmatched_rev_total = 0
    improved_examples: List[Dict[str, Any]] = []
    degraded_examples: List[Dict[str, Any]] = []

    by_category: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "n_questions": 0, "n_revised": 0, "initial_claims": 0, "final_claims": 0,
        "initial_states": Counter(), "final_states": Counter(), "transitions": Counter(),
        "raw_q_oos": 0, "any_claim_oos": 0, "all_claims_insufficient": 0,
    })

    oos_questions = []
    in_scope_raw_oos = 0
    in_scope_any_claim_oos = 0
    in_scope_all_insuff = 0
    in_scope_n = 0

    for rec in records:
        cat = rec.get("category", "Unknown")
        bc = by_category[cat]
        bc["n_questions"] += 1
        if rec.get("status") != "SUCCESS":
            continue

        init_v = rec.get("initial_claim_verifications", [])
        final_v = rec.get("final_claim_verifications", [])
        bc["initial_claims"] += len(init_v)
        bc["final_claims"] += len(final_v)
        for cv in init_v:
            bc["initial_states"][claim_state(cv)] += 1
        for cv in final_v:
            bc["final_states"][claim_state(cv)] += 1

        raw_oos = bool((rec.get("raw_question_scope_check") or {}).get("out_of_scope", False))
        any_claim_oos = any(bool(cv.get("out_of_scope", False)) for cv in init_v)
        all_insuff = (rec.get("initial_risk_assessment") or {}).get("action_recommendation") == "ABSTAIN"

        if raw_oos:
            bc["raw_q_oos"] += 1
        if any_claim_oos:
            bc["any_claim_oos"] += 1
        if all_insuff:
            bc["all_claims_insufficient"] += 1

        if cat == "Out-of-scope (scope gate)":
            oos_questions.append({
                "id": rec["id"],
                "question": rec["question"],
                "raw_question_out_of_scope": raw_oos,
                "raw_scope_score": (rec.get("raw_question_scope_check") or {}).get("scope_score"),
                "any_extracted_claim_out_of_scope": any_claim_oos,
                "initial_action": (rec.get("initial_risk_assessment") or {}).get("action_recommendation"),
                "n_initial_claims": len(init_v),
            })
        else:
            in_scope_n += 1
            if raw_oos:
                in_scope_raw_oos += 1
            if any_claim_oos:
                in_scope_any_claim_oos += 1
            if all_insuff:
                in_scope_all_insuff += 1

        if rec.get("was_revised"):
            bc["n_revised"] += 1
            matched, u_orig, u_rev = match_claims(init_v, final_v)
            unmatched_orig_total += len(u_orig)
            unmatched_rev_total += len(u_rev)
            for oc, fc, sim in matched:
                s1 = claim_state(oc)
                s2 = claim_state(fc)
                transition_matrix[s1][s2] += 1
                tr = classify_transition(s1, s2)
                transition_counts[tr] += 1
                bc["transitions"][tr] += 1
                ex = {
                    "question_id": rec["id"],
                    "category": cat,
                    "question": rec["question"],
                    "similarity": sim,
                    "before_state": s1,
                    "before_verifier_label": oc.get("predicted_label"),
                    "before_claim": oc.get("claim_text"),
                    "after_state": s2,
                    "after_verifier_label": fc.get("predicted_label"),
                    "after_claim": fc.get("claim_text"),
                }
                if tr == "improved":
                    improved_examples.append(ex)
                elif tr == "degraded":
                    degraded_examples.append(ex)

    return {
        "n_questions": len(records),
        "n_success": sum(1 for r in records if r.get("status") == "SUCCESS"),
        "n_revised": sum(1 for r in records if r.get("was_revised")),
        "failures": [{"id": r["id"], "status": r.get("status"), "error": r.get("error"), "failures": r.get("failures")} for r in records if r.get("status") != "SUCCESS" or r.get("failures")],
        "transition_counts": dict(transition_counts),
        "transition_matrix": transition_matrix,
        "unmatched_original_claims_in_revised": unmatched_orig_total,
        "unmatched_revised_claims_in_revised": unmatched_rev_total,
        "by_category": {k: {**v, "initial_states": dict(v["initial_states"]), "final_states": dict(v["final_states"]), "transitions": dict(v["transitions"])} for k, v in by_category.items()},
        "scope_gate_oos_questions": oos_questions,
        "in_scope_summary": {
            "n_in_scope": in_scope_n,
            "raw_question_out_of_scope_count": in_scope_raw_oos,
            "any_claim_out_of_scope_count": in_scope_any_claim_oos,
            "policy_abstain_count": in_scope_all_insuff,
        },
        "improved_examples": improved_examples,
        "degraded_examples": degraded_examples,
    }


def write_summary_md(t1: Dict[str, Any], t2: Dict[str, Any], t1_path: Path, t2_path: Path, out_md: Path) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t2_status_note = ""
    if t2["n_questions"] < 60:
        t2_status_note = (
            f" — **PARTIAL RUN ({t2['n_questions']}/60 completed)**: stopped early on `id={t2['n_questions'] + 1}` "
            "due to Gemini Free Tier daily quota exhaustion (`429 RESOURCE_EXHAUSTED`, "
            "`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, `limit: 500` RPD; reset in ~2h33m). "
            f"Remaining questions (`id={t2['n_questions'] + 1}..60`) were not fabricated or skipped."
        )
    lines = [
        "# Live Benchmark Evaluation Summary",
        "",
        "## 1. Run Metadata",
        f"- **Date:** {now_str}",
        f"- **Git Commit:** `{commit}`",
        f"- **Gemini Model ID:** `{t1.get('model_id')}`",
        f"- **Track 1 (Binary Answer Benchmark):** `n = {t1['n_rows']}` items (`{t1_path.name}`), total live calls: `{t1.get('live_calls_this_run', 'unknown')}`, permanent failures logged: `{len(t1['failures'])}`, stopped early: `{t1.get('stopped_early')}`",
        f"- **Track 2 (Free-Form Pipeline):** `n = {t2['n_questions']}` / `60` items saved (`{t2['n_success']}` succeeded, `{t2['n_revised']}` revised; `{t2_path.name}`), permanent failures logged in saved rows: `{len(t2['failures'])}`{t2_status_note}",
        "",
        "---",
        "",
        "## 2. Track 1: Binary Answer-Level Benchmark (`n = 20`)",
        "",
        "> **Statistical Caution:** With `n = 20`, 95% bootstrap confidence intervals are very wide, and **AUROC and ECE estimates are unreliable** at this sample size.",
        "",
        "| Arm | n | Answered | Accuracy (95% CI) | Halluc. Rate (95% CI) | Fixed vs A | Broken vs A | Net Fixed (95% CI) | ECE (95% CI) |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ]
    for arm in bench.ARM_ORDER:
        s = t1["arms"].get(arm)
        if not s:
            continue
        acc = f"{s['accuracy_overall']:.3f} {s['accuracy_ci95']}" if s["accuracy_overall"] is not None else "N/A"
        hal = f"{s['hallucination_rate_overall']:.3f} {s['hallucination_rate_ci95']}" if s["hallucination_rate_overall"] is not None else "N/A"
        ece_s = f"{s['ece']:.3f} {s['ece_ci95']}" if s["ece"] is not None else "N/A"
        if s["mitigation_vs_A"]:
            m = s["mitigation_vs_A"]
            fix_s = f"{m['fixed']} {m['fixed_ci95']}"
            brk_s = f"{m['broken']} {m['broken_ci95']}"
            net_s = f"{m['net_fixed']:+d} {m['net_fixed_ci95']}"
        else:
            fix_s = brk_s = net_s = "—"
        lines.append(f"| {arm} | {s['n']} | {s['answered']} | {acc} | {hal} | {fix_s} | {brk_s} | {net_s} | {ece_s} |")

    lines += [
        "",
        "### Track 1 Detection AUROC (Predicting whether Arm `A` is wrong)",
        "| Signal | AUROC | 95% Bootstrap CI | n (wrong) |",
        "|---|---:|---|---:|",
    ]
    for sig, val in (t1.get("detection_of_A_errors") or {}).items():
        if val is None:
            lines.append(f"| `{sig}` | n/a | — | — |")
        else:
            lines.append(f"| `{sig}` | {val['auroc']:.3f} | {val['ci95']} | {val['n']} ({val['n_wrong']}) |")

    lines += [
        "",
        "---",
        "",
        "## 3. Track 2: Free-Form Pipeline (`n = " + str(t2["n_questions"]) + "` / `60` Completed, Verifier-Judged Claim Transitions)",
        "",
        "> **Important Note:** No gold labels exist for the 60 open-ended questions. Claim states (`SUPPORTED` = verifier `SUPPORTS` ≥0.50, `CONTRADICTED` = verifier `REFUTES` ≥0.45, `UNSUPPORTED` = evidence retrieved / unresolved, `INSUFFICIENT_EVIDENCE` = no retrieved evidence / unresolved) and transitions below are **verifier-judged transitions** against the SciFact corpus, **not** ground-truth corrections. Verifier `NOT_ENOUGH_INFO` / `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED` is treated as **unresolved**, never as false.",
        "",
        "**Claim Matching Method:** Greedy bipartite matching between initial and revised claims using `max(SequenceMatcher.ratio, token_Jaccard)` with minimum similarity threshold `0.35`.",
        "",
        f"- **Matched revised claim pairs:** `{sum(t2['transition_counts'].values())}` (`improved`: {t2['transition_counts'].get('improved', 0)}, `unchanged`: {t2['transition_counts'].get('unchanged', 0)}, `degraded`: {t2['transition_counts'].get('degraded', 0)}, `lateral`: {t2['transition_counts'].get('lateral', 0)})",
        f"- **Unmatched original claims (dropped/merged in revision):** `{t2['unmatched_original_claims_in_revised']}`",
        f"- **Unmatched revised claims (newly added in revision):** `{t2['unmatched_revised_claims_in_revised']}`",
        "",
        "### Full Verifier-Judged Transition Matrix (Rows = Initial State, Cols = Post-Revision State)",
        "| Initial \\ Post-Revision | SUPPORTED | CONTRADICTED | UNSUPPORTED (unresolved) | INSUFFICIENT_EVIDENCE (unresolved) |",
        "|---|---:|---:|---:|---:|",
    ]
    for s1 in VERIFIER_STATES:
        row = t2["transition_matrix"][s1]
        lines.append(f"| {s1} | {row['SUPPORTED']} | {row['CONTRADICTED']} | {row['UNSUPPORTED']} | {row['INSUFFICIENT_EVIDENCE']} |")

    lines += [
        "",
        "### Per-Category Breakdown (Track 2)",
        "| Category | Questions | Revised | Init Claims | Final Claims | Improved | Unchanged | Degraded | Lateral |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, stats in t2["by_category"].items():
        tr = stats["transitions"]
        lines.append(
            f"| {cat} | {stats['n_questions']} | {stats['n_revised']} | {stats['initial_claims']} | {stats['final_claims']} | "
            f"{tr.get('improved', 0)} | {tr.get('unchanged', 0)} | {tr.get('degraded', 0)} | {tr.get('lateral', 0)} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Scope-Gate Check (Out-of-Scope vs. In-Scope Abstention)",
        "",
        f"### Out-of-Scope Questions (`Out-of-scope (scope gate)`: {len(t2['scope_gate_oos_questions'])} of 5 completed)",
        "| ID | Question | Raw Q Out-of-Scope? | Any Claim Out-of-Scope? | Policy Action |",
        "|---:|---|---:|---:|---|",
    ]
    for oq in t2["scope_gate_oos_questions"]:
        lines.append(f"| {oq['id']} | {oq['question']} | {oq['raw_question_out_of_scope']} | {oq['any_extracted_claim_out_of_scope']} | {oq['initial_action']} |")

    ins = t2["in_scope_summary"]
    lines += [
        "",
        f"### Other {ins['n_in_scope']} In-Scope Questions",
        f"- Raw question flagged out-of-scope: **{ins['raw_question_out_of_scope_count']}/{ins['n_in_scope']}**",
        f"- Answers with >=1 extracted claim flagged out-of-scope: **{ins['any_claim_out_of_scope_count']}/{ins['n_in_scope']}**",
        f"- Answers triggering `ABSTAIN` policy (all claims insufficient evidence): **{ins['policy_abstain_count']}/{ins['n_in_scope']}**",
        "",
        "---",
        "",
        "## 5. Concrete Verifier-Judged Transition Examples",
        "",
        f"### Improved Examples (showing up to 5 of {len(t2['improved_examples'])})",
    ]
    for ex in t2["improved_examples"][:5]:
        lines.append(f"- **Q{ex['question_id']} ({ex['category']}, sim={ex['similarity']}):** `{ex['before_state']}` -> `{ex['after_state']}`")
        lines.append(f"  - *Before:* {ex['before_claim']}")
        lines.append(f"  - *After:* {ex['after_claim']}")
    if not t2["improved_examples"]:
        lines.append("- *(No matched claims transitioned to `SUPPORTED`.)*")

    lines += ["", f"### Degraded Examples (showing up to 5 of {len(t2['degraded_examples'])})"]
    for ex in t2["degraded_examples"][:5]:
        lines.append(f"- **Q{ex['question_id']} ({ex['category']}, sim={ex['similarity']}):** `{ex['before_state']}` -> `{ex['after_state']}`")
        lines.append(f"  - *Before:* {ex['before_claim']}")
        lines.append(f"  - *After:* {ex['after_claim']}")
    if not t2["degraded_examples"]:
        lines.append("- *(No matched claims transitioned from `SUPPORTED` to `CONTRADICTED`/`UNSUPPORTED`/`INSUFFICIENT_EVIDENCE`.)*")

    lines += [
        "",
        "---",
        "",
        "## 6. Limitations",
        f"1. **Small Sample Sizes:** Track 1 uses `n = {t1['n_rows']}` binary questions and Track 2 uses `n = {t2['n_questions']}` open-ended questions; 95% confidence intervals are wide, and AUROC/ECE estimates at `n = 20` are statistically unreliable.",
        "2. **System-Judged Verdicts Only (No Gold Labels in Track 2):** All Track 2 transitions are judged by `ImprovedEngine` (SciFact-trained classical verifier) rather than human clinicians or ground-truth claim annotations. No human adjudication was conducted.",
        "3. **Finite Corpus Coverage:** Evidence retrieval covers only the 5,183 peer-reviewed SciFact abstracts; recent clinical trials (e.g., GLP-1 agonists, COVID-19 therapeutics) or general topics absent from SciFact trigger `NOT_ENOUGH_INFO` / `UNSUPPORTED` (unresolved) or scope-gate abstention.",
        "4. **Single LLM & Prompt Formulation:** Results reflect `gemini-3.5-flash-lite` under the existing prompt templates and default risk thresholds without hyperparameter re-tuning.",
    ]
    if t2["n_questions"] < 60:
        lines.append(
            f"5. **Incomplete Track 2 Due to Daily Quota:** Track 2 completed `{t2['n_questions']}/60` questions (`id=1..{t2['n_questions']}`) before hitting the Gemini Free Tier `500` requests/day limit (`429 RESOURCE_EXHAUSTED`, `retryDelay: ~2h33m`). Questions `id={t2['n_questions'] + 1}..60` (1 `Out-of-scope (scope gate)` and 5 `Boundary and specificity`) remain pending and can be resumed once quota resets."
        )

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track1-json", required=True)
    ap.add_argument("--track2-jsonl", required=True)
    ap.add_argument("--out-md", default=str(RES_DIR / "live_summary.md"))
    args = ap.parse_args()

    t1_p, t2_p, out_p = Path(args.track1_json), Path(args.track2_jsonl), Path(args.out_md)
    t1 = analyze_track1(t1_p)
    t2 = analyze_track2(t2_p)
    write_summary_md(t1, t2, t1_p, t2_p, out_p)
    print("Wrote", out_p)


if __name__ == "__main__":
    main()
