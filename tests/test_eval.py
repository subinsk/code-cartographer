from pathlib import Path

from eval.datasets.schema import DATASETS_DIR, GoldLocation, GoldQA, GoldSet
from eval.metrics import generation as gm
from eval.metrics.retrieval import (
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    score_query,
)
from src.common.types import Chunk
from src.generate.models import Answer, Citation


def _chunk(file, s, e) -> Chunk:
    return Chunk(file, s, e, "python", "x", "b")


def test_relevance_and_metrics():
    golds = [GoldLocation("app.py", 10, 20)]
    chunks = [_chunk("other.py", 1, 5), _chunk("app.py", 12, 18), _chunk("x.py", 1, 2)]
    res = score_query(chunks, golds, k=3)
    assert res["hit_rate"] == 1.0
    assert res["mrr"] == 0.5
    assert 0 < res["precision"] <= 1


def test_metric_edge_cases():
    assert hit_rate_at_k([0, 0, 1], 2) == 0.0
    assert hit_rate_at_k([0, 1], 2) == 1.0
    assert precision_at_k([1, 1, 0, 0], 2) == 1.0
    assert recall_at_k([1, 0, 0], 3, n_gold=2) == 0.5
    assert mrr([0, 0, 1]) == 1 / 3
    assert ndcg_at_k([1, 0], 2) == 1.0


def test_gold_set_loads_and_is_wellformed():
    gs = GoldSet.load(DATASETS_DIR / "sample_repo.json")
    assert gs.repo == "sample_repo"
    assert len(gs.questions) >= 12
    for q in gs.questions:
        if q.type == "insufficient":
            assert q.expect_not_found
        elif q.type == "injection":
            assert q.must_not_contain
        else:
            assert q.gold_locations, q.id


def test_citation_accuracy_vs_gold():
    golds = [GoldLocation("app.py", 10, 20)]
    good = [Citation("app.py", 12, 18, "c1")]
    bad = [Citation("other.py", 1, 2, "c2")]
    assert gm.citation_accuracy(good, golds) == 1.0
    assert gm.citation_accuracy(bad, golds) == 0.0


def test_not_found_correctness():
    ins = GoldQA("q", "?", "insufficient", "NOT_FOUND: x")
    assert gm.not_found_correct(Answer(text="NOT_FOUND: x", sufficient=False), ins)
    assert not gm.not_found_correct(Answer(text="made up", sufficient=True), ins)

    ans = GoldQA("q2", "?", "factual", "real", [GoldLocation("a.py", 1, 2)])
    assert gm.not_found_correct(Answer(text="real", sufficient=True), ans)


def test_retrieval_runner_produces_ablation(tmp_path, monkeypatch):
    from eval.runners import retrieval

    results = retrieval.run(
        "sample_repo", k=8, use_fake_models=True, base_dir=str(tmp_path / "eval")
    )
    assert set(results.keys()) == {"dense_only", "+bm25", "+rerank", "+graph"}
    for stage in results.values():
        assert 0.0 <= stage["hit_rate"] <= 1.0
    assert (Path("eval/reports") / "retrieval_sample_repo_fake.md").exists()
