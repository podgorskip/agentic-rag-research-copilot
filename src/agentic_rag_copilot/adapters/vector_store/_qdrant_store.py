import asyncio
import time
import uuid
from typing import Any, Final, cast

from fastembed import SparseTextEmbedding
from qdrant_client import AsyncQdrantClient, models

from agentic_rag_copilot.domain.models import Chunk, DocumentInfo, Query
from agentic_rag_copilot.domain.protocols import (
    DocumentCatalogProtocol,
    EmbedderProtocol,
    VectorStoreProtocol,
)
from agentic_rag_copilot.logging import get_logger

_logger = get_logger(__name__)

_DENSE_VECTOR_NAME: Final[str] = "dense"
_SPARSE_VECTOR_NAME: Final[str] = "bm25"
_BM25_MODEL: Final[str] = "Qdrant/bm25"
_POINT_ID_NAMESPACE: Final[uuid.UUID] = uuid.UUID("6f1c2a8e-3b4d-4e5f-9a7b-1c2d3e4f5a6b")
_TOP_LEVEL_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset({"chunk_id", "document_id", "text"})
_ENABLED_KEY: Final[str] = "enabled"
_INGESTED_AT_KEY: Final[str] = "ingested_at"
_SCROLL_PAGE_SIZE: Final[int] = 256
# Points ingested before documents could be disabled carry no flag, so only an explicit False hides.
_DISABLED_CONDITION: Final[models.FieldCondition] = models.FieldCondition(
    key=_ENABLED_KEY, match=models.MatchValue(value=False)
)


class QdrantVectorStore(VectorStoreProtocol, DocumentCatalogProtocol):
    """Qdrant-backed store holding dense and sparse (BM25) vectors per chunk.

    Also serves as the document catalog: a document is disabled by flagging its chunks, which
    ``hybrid_search`` then skips.
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: EmbedderProtocol,
        collection_name: str = "chunks",
    ) -> None:
        """Initialize the Qdrant hybrid vector store.

        Args:
            client: Async Qdrant client instance.
            embedder: Embedder used to compute dense vectors when not pre-populated.
            collection_name: Name of the target Qdrant collection.
        """
        self.client = client
        self._embedder = embedder
        self.collection_name = collection_name
        self._bm25_embedder: SparseTextEmbedding | None = None

    async def ensure_collection(self, vector_size: int) -> None:
        """Create the collection with named dense and sparse vectors if it is missing.

        Args:
            vector_size: Dimensionality of the dense embeddings.

        Returns:
            None.

        Raises:
            ValueError: If Qdrant fails while checking or creating the collection.
        """
        try:
            if await self.client.collection_exists(self.collection_name):
                return

            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    _DENSE_VECTOR_NAME: models.VectorParams(
                        size=vector_size, distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    _SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF),
                },
            )
        except Exception as exc:
            _logger.error(f"Failed to ensure Qdrant collection '{self.collection_name}': {exc}")
            raise ValueError(
                f"Failed to ensure Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    async def upsert(self, chunks: list[Chunk]) -> None:
        """Insert or update chunks with dense and BM25 sparse vectors in Qdrant.

        Args:
            chunks: List of Chunk entities to upsert. Missing dense embeddings are computed via
                the configured embedder.

        Returns:
            None.

        Raises:
            ValueError: If embedding generation or Qdrant upsert fails.
        """
        if not chunks:
            return

        embeddings = await self._resolve_chunk_embeddings(chunks)
        await self.ensure_collection(vector_size=len(embeddings[0]))

        ingested_at = time.time()
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk.id)),
                vector={
                    _DENSE_VECTOR_NAME: embedding,
                    _SPARSE_VECTOR_NAME: models.Document(text=chunk.text, model=_BM25_MODEL),
                },
                payload=self._to_payload(chunk, ingested_at),
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        try:
            await self.client.upsert(collection_name=self.collection_name, points=points)
        except Exception as exc:
            _logger.error(f"Failed to upsert {len(points)} chunks into Qdrant: {exc}")
            raise ValueError(f"Failed to upsert chunks into Qdrant: {exc}") from exc

    async def hybrid_search(self, query: Query, top_k: int = 10) -> list[Chunk]:
        """Perform hybrid dense + BM25 retrieval with Reciprocal Rank Fusion.

        Args:
            query: Query model containing text, filters, and optional dense embedding.
            top_k: Maximum number of fused chunks to return.

        Returns:
            Top-k retrieved chunks ordered by fused RRF relevance score.

        Raises:
            ValueError: If query embedding generation or Qdrant search fails.
        """
        if top_k <= 0:
            return []

        dense_embedding = await self._resolve_query_embedding(query)
        bm25_embedding = await self._embed_bm25_query(query.text)
        qdrant_filter = self._build_filter(query.filters)

        try:
            if (await self.client.count(self.collection_name, exact=False)).count == 0:
                return []

            response = await self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_embedding,
                        using=_DENSE_VECTOR_NAME,
                        filter=qdrant_filter,
                        limit=top_k,
                    ),
                    models.Prefetch(
                        query=bm25_embedding,
                        using=_SPARSE_VECTOR_NAME,
                        filter=qdrant_filter,
                        limit=top_k,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            _logger.error(f"Hybrid search failed for collection '{self.collection_name}': {exc}")
            raise ValueError(f"Qdrant hybrid search failed: {exc}") from exc

        return [self._to_chunk(point) for point in response.points]

    async def list_documents(self) -> list[DocumentInfo]:
        """List the ingested documents by aggregating chunk payloads.

        Returns:
            One ``DocumentInfo`` per document, most recently ingested first.

        Raises:
            ValueError: If Qdrant cannot be scrolled.
        """
        try:
            if not await self.client.collection_exists(self.collection_name):
                return []

            sources: dict[str, str] = {}
            counts: dict[str, int] = {}
            enabled: dict[str, bool] = {}
            ingested: dict[str, float] = {}
            offset: Any = None
            while True:
                points, offset = await self.client.scroll(
                    collection_name=self.collection_name,
                    limit=_SCROLL_PAGE_SIZE,
                    offset=offset,
                    with_payload=[
                        "document_id",
                        _ENABLED_KEY,
                        _INGESTED_AT_KEY,
                        "metadata.source_uri",
                    ],
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    document_id = str(payload.get("document_id", ""))
                    metadata = cast("dict[str, Any]", payload.get("metadata") or {})
                    source_uri = metadata.get("source_uri")
                    sources.setdefault(document_id, str(source_uri or document_id))
                    counts[document_id] = counts.get(document_id, 0) + 1
                    ingested[document_id] = max(
                        ingested.get(document_id, 0.0), float(payload.get(_INGESTED_AT_KEY, 0.0))
                    )
                    enabled[document_id] = enabled.get(document_id, True) and bool(
                        payload.get(_ENABLED_KEY, True)
                    )
                if offset is None:
                    break
        except Exception as exc:
            _logger.error(f"Failed to list documents in '{self.collection_name}': {exc}")
            raise ValueError(f"Failed to list documents: {exc}") from exc

        newest_first = sorted(
            counts, key=lambda document_id: (-ingested[document_id], sources[document_id])
        )
        return [
            DocumentInfo(
                document_id=document_id,
                source_uri=sources[document_id],
                chunk_count=counts[document_id],
                enabled=enabled[document_id],
            )
            for document_id in newest_first
        ]

    async def set_document_enabled(self, document_id: str, enabled: bool) -> int:
        """Flag every chunk of a document as enabled or disabled for retrieval.

        Args:
            document_id: Identifier of the document to update.
            enabled: ``True`` to include the document in retrieval, ``False`` to exclude it.

        Returns:
            Number of chunks updated; ``0`` when the document is unknown.

        Raises:
            ValueError: If Qdrant fails while counting or updating.
        """
        selector = models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]
        )
        try:
            if not await self.client.collection_exists(self.collection_name):
                return 0
            chunk_count = (
                await self.client.count(self.collection_name, count_filter=selector, exact=True)
            ).count
            if chunk_count:
                await self.client.set_payload(
                    collection_name=self.collection_name,
                    payload={_ENABLED_KEY: enabled},
                    points=selector,
                )
        except Exception as exc:
            _logger.error(f"Failed to update document '{document_id}': {exc}")
            raise ValueError(f"Failed to update document: {exc}") from exc
        return chunk_count

    async def delete_document(self, document_id: str) -> int:
        """Delete every chunk of a document from the collection.

        Args:
            document_id: Identifier of the document to delete.

        Returns:
            Number of chunks deleted; ``0`` when the document is unknown.

        Raises:
            ValueError: If Qdrant fails while counting or deleting.
        """
        selector = models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]
        )
        try:
            if not await self.client.collection_exists(self.collection_name):
                return 0
            chunk_count = (
                await self.client.count(self.collection_name, count_filter=selector, exact=True)
            ).count
            if chunk_count:
                await self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(filter=selector),
                )
        except Exception as exc:
            _logger.error(f"Failed to delete document '{document_id}': {exc}")
            raise ValueError(f"Failed to delete document: {exc}") from exc
        return chunk_count

    async def _resolve_chunk_embeddings(self, chunks: list[Chunk]) -> list[list[float]]:
        """Return dense embeddings for all chunks, batch-embedding those without one.

        Args:
            chunks: Chunks to resolve embeddings for.

        Returns:
            Dense embedding vectors aligned with ``chunks``.

        Raises:
            ValueError: If the embedder fails or returns a mismatched vector count.
        """
        missing_indices = [idx for idx, chunk in enumerate(chunks) if chunk.embedding is None]
        computed: list[list[float]] = []

        if missing_indices:
            missing_texts = [chunks[idx].text for idx in missing_indices]
            try:
                computed = await self._embedder.embed_batch(missing_texts)
            except Exception as exc:
                _logger.error(f"Failed to embed {len(missing_texts)} chunks: {exc}")
                raise ValueError(f"Failed to embed chunks: {exc}") from exc

            if len(computed) != len(missing_indices):
                raise ValueError(
                    f"Embedder returned {len(computed)} vectors for {len(missing_indices)} chunks"
                )

        computed_iter = iter(computed)
        return [
            chunk.embedding if chunk.embedding is not None else next(computed_iter)
            for chunk in chunks
        ]

    async def _resolve_query_embedding(self, query: Query) -> list[float]:
        """Return the query's dense embedding, computing it if absent.

        Args:
            query: Search query model.

        Returns:
            Dense vector representation of the query.

        Raises:
            ValueError: If embedding generation fails.
        """
        if query.embedding is not None:
            return query.embedding

        try:
            return await self._embedder.embed_text(query.text)
        except Exception as exc:
            _logger.error(f"Failed to embed query '{query.text}': {exc}")
            raise ValueError(f"Failed to embed query: {exc}") from exc

    async def _embed_bm25_query(self, text: str) -> models.SparseVector:
        """Compute a BM25 sparse vector for a query string via FastEmbed.

        Args:
            text: Raw query text to tokenize and weight.

        Returns:
            SparseVector compatible with Qdrant's ``bm25`` index.

        Raises:
            ValueError: If FastEmbed model initialization or inference fails.
        """
        # qdrant-client 1.13 skips client-side Document inference when FusionQuery is paired with
        # a list of Prefetch objects, so we compute the sparse query vector explicitly.
        try:
            sparse_embedding = await asyncio.to_thread(self._compute_bm25_sparse, text)
        except Exception as exc:
            _logger.error(f"Failed to compute BM25 sparse vector for query '{text}': {exc}")
            raise ValueError(f"Failed to compute BM25 query vector: {exc}") from exc
        return sparse_embedding

    def _compute_bm25_sparse(self, text: str) -> models.SparseVector:
        """Run synchronous FastEmbed BM25 inference to build a Qdrant SparseVector.

        Args:
            text: Query text to embed into sparse BM25 weights.

        Returns:
            SparseVector containing token indices and term weights.
        """
        if self._bm25_embedder is None:
            self._bm25_embedder = SparseTextEmbedding(model_name=_BM25_MODEL)
        embedding = next(iter(self._bm25_embedder.query_embed(text)))
        return models.SparseVector(
            indices=embedding.indices.tolist(),
            values=embedding.values.tolist(),
        )

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> models.Filter:
        """Convert domain query filters into a Qdrant Filter.

        Args:
            filters: Key-value filter constraints from ``Query.filters``.

        Returns:
            A Qdrant ``Filter`` with the caller's ``must`` conditions that always excludes
            disabled documents.
        """
        conditions: list[models.Condition] = []
        for raw_key, value in filters.items():
            key = (
                raw_key
                if raw_key in _TOP_LEVEL_PAYLOAD_KEYS or raw_key.startswith("metadata.")
                else f"metadata.{raw_key}"
            )
            if isinstance(value, list | tuple | set | frozenset):
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
                )
            else:
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                )
        return models.Filter(must=conditions or None, must_not=[_DISABLED_CONDITION])

    @staticmethod
    def _to_payload(chunk: Chunk, ingested_at: float) -> dict[str, Any]:
        """Serialize a Chunk into a Qdrant point payload.

        Args:
            chunk: Chunk entity to serialize.
            ingested_at: Unix time of the upsert, used to list documents newest first.

        Returns:
            Dictionary payload stored alongside vectors in Qdrant.
        """
        return {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "text": chunk.text,
            "metadata": chunk.metadata,
            _INGESTED_AT_KEY: ingested_at,
        }

    @staticmethod
    def _to_chunk(point: models.ScoredPoint) -> Chunk:
        """Map a Qdrant ScoredPoint back to a Chunk domain entity.

        Args:
            point: ScoredPoint returned by Qdrant ``query_points``.

        Returns:
            Reconstructed ``Chunk`` with preserved metadata and fused relevance score.

        Raises:
            ValueError: If required payload fields are missing from the point.
        """
        payload = point.payload or {}
        try:
            chunk_id = str(payload["chunk_id"])
            document_id = str(payload["document_id"])
            text = str(payload["text"])
        except KeyError as exc:
            raise ValueError(f"Qdrant point '{point.id}' is missing payload field {exc}") from exc

        raw_metadata = payload.get("metadata")
        metadata: dict[str, Any] = (
            dict(cast("dict[str, Any]", raw_metadata)) if isinstance(raw_metadata, dict) else {}
        )
        return Chunk(
            id=chunk_id,
            document_id=document_id,
            text=text,
            metadata=metadata,
            score=float(point.score),
        )
