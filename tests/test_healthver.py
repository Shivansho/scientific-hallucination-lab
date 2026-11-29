"""Tests for HealthVer integration (loader, splits, corpus conversion, benchmark sampling)."""

import json
from pathlib import Path

import pytest

from experiments import answer_level_benchmark as bench
from src import healthver as hv
from src.config import CORPUS_DIR


def test_healthver_loader_counts_and_splits():
    test = hv.load_healthver("test")
    assert len(test) == 1823
    labels = [r["label"] for r in test]
    assert (labels.count("Supports"), labels.count("Refutes"), labels.count("Neutral")) == (671, 425, 727)

    dev = hv.load_healthver("dev")
    assert len(dev) == 1917

    train = hv.load_healthver("train")
    assert len(train) == 10590

    all_recs = hv.load_healthver("all")
    assert len(all_recs) == 1823 + 1917 + 10590

    with pytest.raises(ValueError):
        hv.load_healthver("invalid_split")


def test_healthver_corpus_docs_schema_and_offset():
    docs = hv.corpus_docs("test")
    assert len(docs) == 463  # 463 unique stripped evidence passages in test split
    sci = {json.loads(line)["doc_id"] for line in open(Path(CORPUS_DIR) / "corpus.jsonl", encoding="utf-8") if line.strip()}

    # Ensure doc_ids use the 20B offset and don't collide with SciFact
    assert all(isinstance(d["doc_id"], int) and d["doc_id"] >= hv.DOC_ID_OFFSET for d in docs)
    assert not sci & {d["doc_id"] for d in docs}

    # Ensure schema conforms to SciFact corpus schema
    assert all(d["title"] == "" and d["abstract"] and all(isinstance(x, str) and x.strip() for x in d["abstract"]) for d in docs)
    assert all(d["source"] == "healthver" for d in docs)


def test_select_healthver_questions_stratified():
    qs = bench.select_healthver_questions(20, seed=0, split="test")
    assert len(qs) == 20
    assert qs == bench.select_healthver_questions(20, seed=0, split="test")  # deterministic
    assert {q["gold"] for q in qs} == {"TRUE", "FALSE"}
    assert all(q["claim"] and isinstance(q["doc_id"], int) for q in qs)

    # Label distribution check in test split: Supports/(Supports+Refutes) = 671 / (671 + 425) = ~0.612
    share_true = sum(q["gold"] == "TRUE" for q in qs) / len(qs)
    assert 0.50 <= share_true <= 0.75


def test_healthver_corpus_switch(monkeypatch):
    from src import improved_engine as ie

    monkeypatch.setenv("USE_HEALTHVER_CORPUS", "0")
    monkeypatch.setenv("USE_PUBMEDQA_CORPUS", "0")
    assert len(ie.load_corpus()) == 5183
    assert ie.active_engine_path().name == "engine.joblib"

    monkeypatch.setenv("USE_HEALTHVER_CORPUS", "1")
    corpus = ie.load_corpus()
    assert len(corpus) == 5183 + 734  # 5,183 SciFact + 734 HealthVer unique passages across all splits
    assert ie.active_engine_path().name == "engine_healthver.joblib"
