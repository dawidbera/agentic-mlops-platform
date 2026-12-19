"""Unit tests for Haystack chunking, Qdrant vector indexing, and hybrid citations."""

from agents.haystack_rag import HaystackRagService


def test_haystack_indexing_and_hybrid_citation_retrieval() -> None:
    """Verify documents are chunked into Qdrant and retrieved with attributed citations."""
    service = HaystackRagService(in_memory=True, split_length=25, split_overlap=5)
    written = service.seed_default_knowledge_base()
    assert written >= 4
    assert service.document_store.count_documents() >= 4

    drift_res = service.retrieve("When does Evidently PSI trigger Prefect retraining?", top_k=2)
    assert len(drift_res.chunks) == 2
    assert len(drift_res.citations) == 2
    assert drift_res.citations[0].source == "runbooks/evidently-drift-retraining.md"
    assert drift_res.citations[0].score > 0.0

    fairness_res = service.retrieve("What Fairlearn demographic parity threshold is required?")
    assert fairness_res.citations[0].source == "policy/mlflow-fairness-gate.md"
