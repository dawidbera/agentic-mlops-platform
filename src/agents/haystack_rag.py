"""Haystack 2.x + Qdrant RAG indexing, hybrid reranking, and citation extraction."""

import hashlib
import math
import re
from dataclasses import dataclass, replace

from haystack import Document, Pipeline, component
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

EMBEDDING_DIM = 128
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

DEFAULT_KNOWLEDGE_DOCS: tuple[dict[str, str], ...] = (
    {
        "title": "Bearing Vibration Maintenance SOP",
        "source": "sop/maintenance-vibration-v2.md",
        "content": (
            "Industrial turbines and centrifugal pumps experiencing vibration above 4.5 mm/s "
            "or bearing temperatures exceeding 82 C must undergo immediate bearing inspection "
            "and lubrication check. If error_count_24h exceeds 3 alerts, schedule preventive "
            "shutdown before continuous operation."
        ),
    },
    {
        "title": "Model Promotion and Fairlearn Governance Policy",
        "source": "policy/mlflow-fairness-gate.md",
        "content": (
            "Every predictive maintenance model registered in MLflow must achieve F1 >= 0.80, "
            "ROC-AUC >= 0.82, and Fairlearn demographic parity difference <= 0.10 across "
            "facility regions (eu-west and us-east) prior to receiving the champion alias."
        ),
    },
    {
        "title": "Drift Monitoring and Automated Retraining Runbook",
        "source": "runbooks/evidently-drift-retraining.md",
        "content": (
            "Evidently monitors sensor covariate shift using Population Stability Index (PSI) "
            "and Kolmogorov-Smirnov tests. When maximum PSI exceeds 0.25 or dataset drift "
            "share reaches 0.30, Prefect triggers the automated retraining pipeline."
        ),
    },
    {
        "title": "Sovereign LLM Serving and QLoRA Guidelines",
        "source": "policy/vllm-qlora-serving.md",
        "content": (
            "Local agentic inference runs via OpenAI-compatible vLLM or Llama.cpp CPU "
            "fallback endpoints. Domain adaptations use reproducible QLoRA fine-tuning "
            "tracked in MLflow and validated against base model latency and accuracy."
        ),
    },
)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for deterministic embeddings and reranking."""
    return _TOKEN_RE.findall(text.lower())


def compute_deterministic_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Compute an L2-normalized deterministic hashed embedding vector for offline/CI use."""
    vector = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        vector[0] = 1.0
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        vector[0] = 1.0
        return vector
    return [v / norm for v in vector]


@component
class DeterministicTextEmbedder:
    """Haystack component generating deterministic normalized query embeddings."""

    @component.output_types(embedding=list[float])
    def run(self, text: str) -> dict[str, list[float]]:
        """Embed a single query string."""
        return {"embedding": compute_deterministic_embedding(text)}


@component
class DeterministicDocumentEmbedder:
    """Haystack component attaching deterministic embeddings to document chunks."""

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """Attach an embedding vector to each document without mutating inputs."""
        embedded = [
            replace(doc, embedding=compute_deterministic_embedding(doc.content or ""))
            for doc in documents
        ]
        return {"documents": embedded}


@component
class HybridLexicalReranker:
    """Combine dense Qdrant cosine scores with lexical token-overlap reranking."""

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k

    @component.output_types(documents=list[Document])
    def run(self, query: str, documents: list[Document]) -> dict[str, list[Document]]:
        """Rerank retrieved candidate chunks by fused dense + lexical score."""
        query_tokens = set(_tokenize(query))
        rescored: list[Document] = []
        for doc in documents:
            doc_tokens = set(_tokenize(doc.content or ""))
            overlap = (
                len(query_tokens & doc_tokens) / max(1, len(query_tokens)) if query_tokens else 0.0
            )
            dense_score = float(doc.score or 0.0)
            fused_score = round(0.55 * dense_score + 0.45 * overlap, 4)
            rescored.append(replace(doc, score=fused_score))

        rescored.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        return {"documents": rescored[: self.top_k]}


@dataclass(frozen=True)
class Citation:
    """Attributed source citation extracted from retrieved Haystack chunks."""

    doc_id: str
    title: str
    source: str
    score: float
    snippet: str


@dataclass(frozen=True)
class RagRetrievalResult:
    """Result payload from a Haystack + Qdrant retrieval pass."""

    query: str
    chunks: list[str]
    citations: list[Citation]


class HaystackRagService:
    """Manages chunking, Qdrant vector indexing, and hybrid retrieval via Haystack pipelines."""

    def __init__(
        self,
        *,
        qdrant_url: str | None = None,
        index_name: str = "platform_knowledge",
        in_memory: bool = True,
        split_length: int = 45,
        split_overlap: int = 8,
    ) -> None:
        if in_memory or not qdrant_url:
            self.document_store = QdrantDocumentStore(
                location=":memory:",
                index=index_name,
                embedding_dim=EMBEDDING_DIM,
                recreate_index=True,
                progress_bar=False,
            )
        else:
            self.document_store = QdrantDocumentStore(
                url=qdrant_url,
                index=index_name,
                embedding_dim=EMBEDDING_DIM,
                recreate_index=False,
                progress_bar=False,
            )

        self._indexing_pipeline = Pipeline()
        self._indexing_pipeline.add_component(
            "splitter",
            DocumentSplitter(
                split_by="word",
                split_length=split_length,
                split_overlap=split_overlap,
            ),
        )
        self._indexing_pipeline.add_component("embedder", DeterministicDocumentEmbedder())
        self._indexing_pipeline.add_component(
            "writer", DocumentWriter(document_store=self.document_store)
        )
        self._indexing_pipeline.connect("splitter.documents", "embedder.documents")
        self._indexing_pipeline.connect("embedder.documents", "writer.documents")

        self._retrieval_pipeline = Pipeline()
        self._retrieval_pipeline.add_component("text_embedder", DeterministicTextEmbedder())
        self._retrieval_pipeline.add_component(
            "retriever",
            QdrantEmbeddingRetriever(document_store=self.document_store, top_k=8),
        )
        self._retrieval_pipeline.add_component("reranker", HybridLexicalReranker(top_k=3))
        self._retrieval_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
        self._retrieval_pipeline.connect("retriever.documents", "reranker.documents")

    def index_documents(self, records: list[dict[str, str]]) -> int:
        """Split, embed, and write documents into the Qdrant store."""
        docs = [
            Document(
                content=rec["content"],
                meta={
                    "title": rec.get("title", "Untitled"),
                    "source": rec.get("source", "internal"),
                },
            )
            for rec in records
        ]
        result = self._indexing_pipeline.run({"splitter": {"documents": docs}})
        written = int(result["writer"]["documents_written"])
        return written

    def seed_default_knowledge_base(self) -> int:
        """Populate Qdrant with standard operational SOPs and ML governance policies."""
        if self.document_store.count_documents() > 0:
            return 0
        return self.index_documents(list(DEFAULT_KNOWLEDGE_DOCS))

    def retrieve(self, query: str, top_k: int = 3) -> RagRetrievalResult:
        """Retrieve hybrid-reranked chunks and attributed citations for a query."""
        result = self._retrieval_pipeline.run(
            {
                "text_embedder": {"text": query},
                "reranker": {"query": query},
            }
        )
        docs: list[Document] = result["reranker"]["documents"][:top_k]
        chunks: list[str] = []
        citations: list[Citation] = []

        for doc in docs:
            content = (doc.content or "").strip()
            chunks.append(content)
            citations.append(
                Citation(
                    doc_id=str(doc.id),
                    title=str(doc.meta.get("title", "Untitled")),
                    source=str(doc.meta.get("source", "internal")),
                    score=round(float(doc.score or 0.0), 4),
                    snippet=content[:180],
                )
            )

        return RagRetrievalResult(query=query, chunks=chunks, citations=citations)
