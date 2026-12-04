"""Track 2: Run ScientificHallucinationPipeline live on the 60 open-ended questions CSV.

Preserves exact pipeline logic, risk weights, thresholds, and verifier models while:
1. Enforcing free-tier rate-limit pacing (--rpm) and up to 3 retries with explicit failure logging.
2. Capturing BOTH pre-revision (`initial_claim_verifications`) and post-revision (`final_claim_verifications`)
   records per question.
3. Writing each completed question immediately to JSONL so interrupted runs resume cleanly.
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.answer_generator import GeminiClientManager, generate_answer, get_client_manager, revise_answer  # noqa: E402
from src.claim_extractor import extract_claims  # noqa: E402
from src.config import EXPERIMENTS_RESULTS_DIR  # noqa: E402
from src.metacognitive_review import self_assess_claims, self_evaluate  # noqa: E402
from src.pipeline import ScientificHallucinationPipeline  # noqa: E402
from src.risk_scoring import calculate_risk_score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("LiveFreeform")


class QuotaExhausted(Exception):
    pass


class PacedClientWrapper:
    """Wraps GeminiClientManager with RPM pacing, up to 3 retries on 429/errors, and failure logging."""

    def __init__(
        self,
        base_client: GeminiClientManager,
        rpm: float = 5.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.base_client = base_client
        self.model_name = base_client.model_name
        self.is_mock_mode = base_client.is_mock_mode
        self.min_gap = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.max_retries = max_retries
        self.sleep = sleep_fn
        self._last = 0.0
        self.total_calls = 0
        self.question_failures: List[Dict[str, Any]] = []

    @staticmethod
    def _is_quota(err: Any) -> bool:
        e = str(err or "").lower()
        return any(s in e for s in ("429", "resource_exhausted", "quota", "rate limit"))

    def _pace(self) -> None:
        wait = self.min_gap - (time.time() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.time()

    def generate_content(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Any] = None,
        response_mime_type: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        rate_hits = 0
        last_res: Dict[str, Any] = {"text": "", "raw_response": None, "latency_s": 0.0, "token_count": None, "status": "ERROR", "error": "not attempted"}
        for attempt in range(self.max_retries + 1):
            self._pace()
            self.total_calls += 1
            # Disable inner retries so our paced loop controls exact retry count (up to 3 retries) & quota waits
            prev_retries = self.base_client.max_retries
            self.base_client.max_retries = 0
            try:
                res = self.base_client.generate_content(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    response_mime_type=response_mime_type,
                    temperature=temperature,
                )
            finally:
                self.base_client.max_retries = prev_retries
            last_res = res
            if res.get("status") == "SUCCESS":
                return res
            err = res.get("error") or res.get("status")
            if self._is_quota(err):
                rate_hits += 1
                logger.warning("Quota/rate hit (%d) on attempt %d/%d: %s", rate_hits, attempt + 1, self.max_retries + 1, err)
                if rate_hits >= 3:
                    self.question_failures.append({"attempt": attempt + 1, "error": str(err)})
                    raise QuotaExhausted(f"Repeated quota exhaustion: {err}")
                self.sleep(65.0)
                continue
            logger.warning("Gemini call failed on attempt %d/%d: %s", attempt + 1, self.max_retries + 1, err)
            if attempt < self.max_retries:
                self.sleep(2.0 * (attempt + 1))

        self.question_failures.append({"attempts": self.max_retries + 1, "error": str(last_res.get("error"))})
        logger.error("Gemini call failed after %d attempts: %s", self.max_retries + 1, last_res.get("error"))
        return last_res


def load_open_ended_csv(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return [
            {
                "id": str(r["id"]).strip(),
                "category": (r.get("category") or "").strip(),
                "question": (r.get("question") or "").strip(),
                "purpose": (r.get("purpose") or "").strip(),
            }
            for r in csv.DictReader(f)
            if (r.get("question") or "").strip()
        ]


def run_one_question(
    item: Dict[str, str],
    pipeline: ScientificHallucinationPipeline,
    paced_client: PacedClientWrapper,
) -> Dict[str, Any]:
    paced_client.question_failures = []
    q_text = item["question"]
    t0 = time.time()

    # Check scope gate on raw question text as well (diagnostic for Track 2 Step 5)
    engine = pipeline._get_engine()
    raw_q_verify = engine.verify(q_text, top_k=pipeline.retrieval_top_k) if engine is not None else {}

    gen_res = generate_answer(q_text, client_manager=paced_client)
    initial_answer = gen_res.get("answer", "")
    if not initial_answer:
        return {
            **item,
            "model_id": paced_client.model_name,
            "status": "ERROR",
            "error": gen_res.get("error") or "Empty initial answer",
            "failures": list(paced_client.question_failures),
            "raw_question_scope_check": {
                "out_of_scope": bool(raw_q_verify.get("out_of_scope", False)),
                "scope_score": raw_q_verify.get("scope_score"),
                "predicted_label": raw_q_verify.get("predicted_label"),
            },
            "total_latency_s": round(time.time() - t0, 3),
        }

    initial_claims = extract_claims(initial_answer, client_manager=paced_client)
    initial_verifications, all_evidence = pipeline._verify_claims_batch(initial_claims)

    self_conf = {} if os.getenv("SELF_ASSESS", "1") == "0" else self_assess_claims(q_text, initial_claims, paced_client)
    for cv in initial_verifications:
        info = self_conf.get(cv.get("claim_id"))
        if info:
            cv["self_confidence"] = info["self_confidence"]

    meta_review = self_evaluate(
        question=q_text,
        answer=initial_answer,
        evidence=all_evidence,
        client_manager=paced_client,
    )

    initial_risk = calculate_risk_score(claim_verifications=initial_verifications, metacognitive_review=meta_review)
    initial_risk_no_review = calculate_risk_score(claim_verifications=initial_verifications, metacognitive_review=None)

    final_answer = initial_answer
    final_claims = initial_claims
    final_verifications = initial_verifications
    final_risk = initial_risk
    was_revised = False
    revision_log: List[str] = []

    if pipeline.max_revisions > 0 and initial_risk.get("action_recommendation") == "REVISE_REQUIRED":
        rev_res = revise_answer(
            question=q_text,
            answer=initial_answer,
            verification_report={"claim_verifications": initial_verifications},
            client_manager=paced_client,
        )
        revised_text = rev_res.get("revised_answer", "")
        if revised_text and revised_text != initial_answer:
            was_revised = True
            final_answer = revised_text
            revision_log.extend(rev_res.get("changes_made", ["Answer revised according to verified evidence."]))
            final_claims = extract_claims(final_answer, client_manager=paced_client)
            final_verifications, _ = pipeline._verify_claims_batch(final_claims)
            final_risk = calculate_risk_score(claim_verifications=final_verifications, metacognitive_review=None)

    return {
        **item,
        "model_id": paced_client.model_name,
        "status": "SUCCESS",
        "original_answer": initial_answer,
        "initial_claims": initial_claims,
        "initial_claim_verifications": initial_verifications,
        "initial_risk_assessment": initial_risk,
        "initial_risk_score_without_review": initial_risk_no_review.get("composite_risk_score"),
        "metacognitive_review": meta_review,
        "was_revised": was_revised,
        "revision_changes": revision_log,
        "revised_answer": final_answer,
        "final_claims": final_claims,
        "final_claim_verifications": final_verifications,
        "final_risk_assessment": final_risk,
        "risk_change_like_for_like": (
            round(final_risk.get("composite_risk_score", 0.0) - initial_risk_no_review.get("composite_risk_score", 0.0), 3)
            if was_revised else 0.0
        ),
        "raw_question_scope_check": {
            "out_of_scope": bool(raw_q_verify.get("out_of_scope", False)),
            "scope_score": raw_q_verify.get("scope_score"),
            "scope_threshold": raw_q_verify.get("scope_threshold"),
            "predicted_label": raw_q_verify.get("predicted_label"),
        },
        "failures": list(paced_client.question_failures),
        "total_latency_s": round(time.time() - t0, 3),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="experiments/data/hallucination_benchmark_questions.csv")
    ap.add_argument("--out-jsonl", default=None)
    ap.add_argument("--rpm", type=float, default=5.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--verifier-model", default="auto")
    args = ap.parse_args(argv)

    base_client = get_client_manager()
    if base_client.is_mock_mode:
        sys.exit("Refusing to run Track 2 in mock mode. Configure GEMINI_API_KEY in .env.")

    paced = PacedClientWrapper(base_client, rpm=args.rpm, max_retries=args.max_retries)
    pipeline = ScientificHallucinationPipeline(
        verifier_model=args.verifier_model,
        max_revisions=1,
        retrieval_top_k=3,
        client_manager=paced,
    )

    items = load_open_ended_csv(Path(args.csv))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_jsonl) if args.out_jsonl else (Path(EXPERIMENTS_RESULTS_DIR) / f"live_freeform_{ts}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "SUCCESS":
                    done_ids.add(str(rec["id"]))

    logger.info("Track 2 Free-form Pipeline: %d total questions, %d already completed, model=%s, rpm=%.1f, out=%s",
                len(items), len(done_ids), base_client.model_name, args.rpm, out_path)

    for idx, item in enumerate(items):
        if str(item["id"]) in done_ids:
            continue
        try:
            res = run_one_question(item, pipeline, paced)
        except QuotaExhausted as qe:
            logger.error("Stopping early on question id=%s due to quota exhaustion: %s", item["id"], qe)
            break
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        logger.info("[%d/%d] id=%s cat=%r revised=%s risk=%.3f->%.3f calls=%d failures=%d",
                    idx + 1, len(items), item["id"], item["category"], res.get("was_revised"),
                    res.get("initial_risk_score_without_review") or 0.0,
                    (res.get("final_risk_assessment") or {}).get("composite_risk_score") or 0.0,
                    paced.total_calls, len(res.get("failures", [])))

    print(f"Done. Output written to {out_path} (total live calls: {paced.total_calls})")


if __name__ == "__main__":
    main()
