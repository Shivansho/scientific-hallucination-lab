"""HealthVer (Sarrouti et al., Findings of EMNLP 2021) support: loader, official splits, and corpus builder.

HealthVer contains 14,330 health-related claim-evidence pairs collected from public search queries
and forums, verified against scientific evidence from PubMed and COVID-19 research articles.

Labels: 'Supports' -> 'TRUE', 'Refutes' -> 'FALSE', 'Neutral' -> 'UNSURE'.
Each record includes the natural language claim, the scientific evidence text, the gold label,
and the original query/topic.

Two uses in this project:
1. Answer-level benchmark: `python -m experiments.answer_level_benchmark --dataset healthver`
2. Extra retrieval corpus: with `USE_HEALTHVER_CORPUS=1` the evidence passages are mapped to corpus
   documents and a separate engine file (models/improved/engine_healthver.joblib) is used.
"""

import argparse
import csv
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import CORPUS_DIR, DATA_DIR

HEALTHVER_DIR = Path(DATA_DIR) / "healthver"
CORPUS_FILE = Path(CORPUS_DIR) / "healthver_corpus.jsonl"
DOC_ID_OFFSET = 20_000_000_000

_BASE_URL = "https://raw.githubusercontent.com/sarrouti/healthver/master/data/"
RAW_FILES = {
    "healthver_train.csv": _BASE_URL + "healthver_train.csv",
    "healthver_dev.csv": _BASE_URL + "healthver_dev.csv",
    "healthver_test.csv": _BASE_URL + "healthver_test.csv",
}

LABEL_TO_GOLD = {
    "Supports": "TRUE",
    "Refutes": "FALSE",
}  # "Neutral" has no binary TRUE/FALSE equivalent and is excluded from binary scoring


def download(force: bool = False) -> None:
    """Downloads official HealthVer CSV files from GitHub if not already cached."""
    HEALTHVER_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    for name, url in RAW_FILES.items():
        dest = HEALTHVER_DIR / name
        if dest.exists() and not force:
            continue
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())


def load_healthver(split: str = "test") -> List[Dict[str, Any]]:
    """Loads records from the requested split ('test', 'dev', 'train', or 'all')."""
    if split not in ("test", "dev", "train", "all"):
        raise ValueError(f"split must be 'test', 'dev', 'train', or 'all', got '{split}'")

    download()
    splits_to_load = ["train", "dev", "test"] if split == "all" else [split]
    records = []

    # Map unique evidence texts to consistent doc_ids
    # Evidence texts can be shared across multiple claims
    evidence_to_id: Dict[str, int] = {}

    for sp in ["train", "dev", "test"]:
        path = HEALTHVER_DIR / f"healthver_{sp}.csv"
        if not path.exists():
            continue
        with open(path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                ev_text = (row.get("evidence") or "").strip()
                if not ev_text:
                    continue
                if ev_text not in evidence_to_id:
                    evidence_to_id[ev_text] = DOC_ID_OFFSET + len(evidence_to_id) + 1

                if sp in splits_to_load:
                    raw_id = row.get("id", f"{sp}_{idx}")
                    label = (row.get("label") or "").strip()
                    claim = (row.get("claim") or "").strip()
                    doc_id = evidence_to_id[ev_text]

                    records.append({
                        "id": f"hv_{raw_id}",
                        "raw_id": raw_id,
                        "claim": claim,
                        "evidence": ev_text,
                        "label": label,
                        "gold": LABEL_TO_GOLD.get(label),
                        "split": sp,
                        "doc_id": doc_id,
                        "topic_ip": row.get("topic_ip", ""),
                        "question": row.get("question", "").strip(),
                    })

    return records


def corpus_docs(split: str = "all") -> List[Dict[str, Any]]:
    """Extracts unique HealthVer evidence passages as SciFact-compatible corpus documents."""
    from src.claim_extractor import split_scientific_sentences

    records = load_healthver(split)
    unique_ev: Dict[int, str] = {}
    for r in records:
        if r["doc_id"] not in unique_ev:
            unique_ev[r["doc_id"]] = r["evidence"]

    docs = []
    for doc_id, ev_text in sorted(unique_ev.items()):
        sents = [s for s in split_scientific_sentences(ev_text) if s.strip()]
        docs.append({
            "doc_id": doc_id,
            "title": "",
            "abstract": sents if sents else [ev_text],
            "structured": False,
            "source": "healthver",
        })
    return docs


def write_corpus_file(path: Path = CORPUS_FILE, split: str = "all") -> int:
    """Builds and writes data/corpus/healthver_corpus.jsonl."""
    docs = corpus_docs(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return len(docs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help="(re)download HealthVer CSVs from GitHub")
    ap.add_argument("--build-corpus", action="store_true", help="write data/corpus/healthver_corpus.jsonl")
    args = ap.parse_args(argv)

    if args.download:
        download(force=True)
        print(f"Downloaded HealthVer splits into {HEALTHVER_DIR}")
    if args.build_corpus:
        count = write_corpus_file()
        print(f"Wrote {count} unique evidence documents to {CORPUS_FILE}")


if __name__ == "__main__":
    main()
