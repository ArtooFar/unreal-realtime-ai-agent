from __future__ import annotations

import asyncio
import hashlib
import json
import math
import mimetypes
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig
from .sources import read_source_file, source_files


RUNTIME_DIR = Path(__file__).resolve().parents[1]


WORD_RE = re.compile(r"[\wÀ-ÿ]{2,}", re.IGNORECASE)


@dataclass(slots=True)
class SearchResult:
    source: str
    text: str
    score: float = 0.0


class SourceSearchService:
    def __init__(self, config: AppConfig):
        self.config = config
        self._backend: SourceSearchBackend | None = None

    @property
    def is_configured(self) -> bool:
        return bool(source_files(self.config.sources))

    async def prepare(self) -> str:
        if not self.is_configured:
            self._backend = EmptySourceSearchBackend()
            return "Nenhuma pasta de fontes configurada."

        self._backend = self._build_backend()
        started_at = time.perf_counter()
        message = await self._backend.prepare()
        prepare_seconds = time.perf_counter() - started_at

        warmup_message = ""
        if self._backend.name == "local_embeddings":
            warmup_started_at = time.perf_counter()
            await self._backend.search(
                "BB84 emissor polarizador divisor detector foton",
                1,
            )
            warmup_seconds = time.perf_counter() - warmup_started_at
            warmup_message = f" Inferencia aquecida em {warmup_seconds:.2f}s."

        return f"{message} Preparacao total: {prepare_seconds:.2f}s.{warmup_message}"

    async def search(self, query: str, max_results: int | None = None) -> dict[str, Any]:
        if self._backend is None:
            await self.prepare()

        max_results = max_results or self.config.sources.max_search_results
        results = await self._backend.search(query, max_results)
        return {
            "ok": True,
            "query": query,
            "backend": self._backend.name,
            "results": [
                {"source": result.source, "score": result.score, "text": result.text}
                for result in results
            ],
        }

    def _build_backend(self) -> "SourceSearchBackend":
        backend = self.config.sources.search_backend
        if backend == "auto":
            backend = "gemini_file_search"

        if backend in ("gemini", "gemini_file_search", "gemini_file_store"):
            if self.config.gemini.api_key:
                return GeminiFileSearchSourceSearch(self.config)
            return LocalSourceSearch(self.config)

        if backend in ("local_embedding", "local_embeddings", "sentence_transformers"):
            return LocalEmbeddingSourceSearch(self.config)

        if backend in ("embedding", "embeddings", "gemini_embedding", "gemini_embeddings"):
            if self.config.gemini.api_key:
                return GeminiEmbeddingSourceSearch(self.config)
            return LocalSourceSearch(self.config)

        if backend in ("local", "terms", "keyword", "keywords"):
            return LocalSourceSearch(self.config)

        raise RuntimeError(
            "SOURCE_SEARCH_BACKEND invalido. Use auto, gemini_file_search, "
            "gemini_embedding, local_embeddings ou local."
        )


class SourceSearchBackend:
    name = "base"

    async def prepare(self) -> str:
        raise NotImplementedError

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        raise NotImplementedError


class EmptySourceSearchBackend(SourceSearchBackend):
    name = "none"

    async def prepare(self) -> str:
        return "Nenhuma fonte carregada."

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        return []


class LocalSourceSearch(SourceSearchBackend):
    name = "local"

    def __init__(self, config: AppConfig):
        self.config = config
        self._chunks: list[SearchResult] = []

    async def prepare(self) -> str:
        self._chunks = await asyncio.to_thread(self._build_index)
        return f"Indice local de fontes pronto ({len(self._chunks)} trechos)."

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        query_terms = _tokens(query)
        if not query_terms:
            return []

        normalized_query = _normalize_for_search(query)
        scored: list[SearchResult] = []
        for chunk in self._chunks:
            searchable_text = f"{Path(chunk.source).name}\n{chunk.text}"
            chunk_terms = _tokens(searchable_text)
            score = sum(chunk_terms.count(term) for term in query_terms)
            source_terms = _tokens(Path(chunk.source).name)
            score += sum(2 for term in query_terms if term in source_terms)
            if normalized_query in _normalize_for_search(searchable_text):
                score += 5
            if score > 0:
                scored.append(SearchResult(chunk.source, chunk.text, float(score)))

        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:max_results]

    def _build_index(self) -> list[SearchResult]:
        chunks: list[SearchResult] = []
        remaining = self.config.sources.max_total_chars
        for path in source_files(self.config.sources):
            if remaining <= 0:
                break
            if not path.exists():
                continue
            text = read_source_file(path).strip()
            if not text:
                continue
            text = text[: self.config.sources.max_chars_per_file]
            if len(text) > remaining:
                text = text[:remaining]
            remaining -= len(text)
            for chunk in _chunk_text(text, self.config.sources.max_result_chars):
                chunks.append(SearchResult(source=str(path), text=chunk))
        return chunks


class GeminiEmbeddingSourceSearch(SourceSearchBackend):
    name = "gemini_embedding_local"

    def __init__(self, config: AppConfig):
        self.config = config
        self._cache_path = Path(config.sources.cache_dir) / "gemini_embedding_sources.json"
        self._items: list[dict[str, Any]] = []

    async def prepare(self) -> str:
        try:
            return await asyncio.to_thread(self._prepare_sync)
        except Exception as exc:
            self._fallback = LocalSourceSearch(self.config)
            message = await self._fallback.prepare()
            return f"Falha ao preparar embeddings locais ({exc}). Usando fallback por termos. {message}"

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        if not self._items:
            return []
        try:
            return await asyncio.to_thread(self._search_sync, query, max_results)
        except Exception as exc:
            print(f"Falha na busca por embeddings; usando termo local: {exc}")
            fallback = LocalSourceSearch(self.config)
            fallback._chunks = [
                SearchResult(source=str(item["source"]), text=str(item["text"]))
                for item in self._items
            ]
            return await fallback.search(query, max_results)

    def _prepare_sync(self) -> str:
        chunks = LocalSourceSearch(self.config)._build_index()
        model = self.config.sources.gemini_embedding_model
        cache = self._load_embedding_cache()
        cached_items = {
            item.get("key"): item
            for item in cache.get("items", [])
            if item.get("embedding") and cache.get("model") == model
        }

        self._items = []
        missing: list[tuple[str, SearchResult]] = []
        for chunk in chunks:
            key = _embedding_cache_key(model, chunk)
            cached = cached_items.get(key)
            if cached:
                self._items.append(cached)
            else:
                missing.append((key, chunk))

        if missing:
            client = self._client()
            for start in range(0, len(missing), self.config.sources.embedding_batch_size):
                batch = missing[start : start + self.config.sources.embedding_batch_size]
                texts = [chunk.text for _, chunk in batch]
                vectors = self._embed(
                    client,
                    texts,
                    task_type="RETRIEVAL_DOCUMENT",
                )
                for (key, chunk), vector in zip(batch, vectors):
                    self._items.append(
                        {
                            "key": key,
                            "source": chunk.source,
                            "text": chunk.text,
                            "embedding": vector,
                        }
                    )
            self._save_embedding_cache({"model": model, "items": self._items})

        return (
            "Indice local com embeddings Gemini pronto "
            f"({len(self._items)} trechos, {len(missing)} novos, model={model})."
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        client = self._client()
        query_vector = self._embed(client, [query], task_type="RETRIEVAL_QUERY")[0]
        scored: list[SearchResult] = []
        for item in self._items:
            score = _cosine_similarity(query_vector, item["embedding"])
            scored.append(
                SearchResult(
                    source=str(item["source"]),
                    text=str(item["text"])[: self.config.sources.max_result_chars],
                    score=score,
                )
            )
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:max_results]

    def _embed(self, client, texts: list[str], *, task_type: str) -> list[list[float]]:
        from google.genai import types

        response = client.models.embed_content(
            model=self.config.sources.gemini_embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors: list[list[float]] = []
        for embedding in response.embeddings or []:
            vectors.append([float(value) for value in (embedding.values or [])])
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Embedding retornou {len(vectors)} vetores para {len(texts)} textos."
            )
        return vectors

    def _client(self):
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai nao esta instalado; rode pip install -r requirements.txt."
            ) from exc
        return genai.Client(api_key=self.config.gemini.api_key)

    def _load_embedding_cache(self) -> dict[str, Any]:
        if not self._cache_path.exists():
            return {"items": []}
        return json.loads(self._cache_path.read_text(encoding="utf-8"))

    def _save_embedding_cache(self, payload: dict[str, Any]) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class LocalEmbeddingSourceSearch(SourceSearchBackend):
    name = "local_embeddings"

    def __init__(self, config: AppConfig):
        self.config = config
        self._cache_path = Path(config.sources.cache_dir) / "local_embedding_sources.json"
        self._model_cache_dir = _runtime_path(config.sources.local_model_cache_dir)
        self._items: list[dict[str, Any]] = []
        self._model = None

    async def prepare(self) -> str:
        return await asyncio.to_thread(self._prepare_sync)

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        if not self._items:
            return []
        return await asyncio.to_thread(self._search_sync, query, max_results)

    def _prepare_sync(self) -> str:
        chunks = LocalSourceSearch(self.config)._build_index()
        model_name = self.config.sources.local_embedding_model
        model = self._load_model()
        cache = self._load_embedding_cache()
        cached_items = {
            item.get("key"): item
            for item in cache.get("items", [])
            if item.get("embedding") and cache.get("model") == model_name
        }

        self._items = []
        missing: list[tuple[str, SearchResult]] = []
        for chunk in chunks:
            key = _embedding_cache_key(model_name, chunk)
            cached = cached_items.get(key)
            if cached:
                self._items.append(cached)
            else:
                missing.append((key, chunk))

        if missing:
            for start in range(0, len(missing), self.config.sources.embedding_batch_size):
                batch = missing[start : start + self.config.sources.embedding_batch_size]
                texts = [chunk.text for _, chunk in batch]
                vectors = self._embed(model, texts)
                for (key, chunk), vector in zip(batch, vectors):
                    self._items.append(
                        {
                            "key": key,
                            "source": chunk.source,
                            "text": chunk.text,
                            "embedding": vector,
                        }
                    )
            self._save_embedding_cache({"model": model_name, "items": self._items})

        return (
            "Indice local com embeddings pronto "
            f"({len(self._items)} trechos, {len(missing)} novos, "
            f"model={model_name}, cache={self._model_cache_dir})."
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        model = self._load_model()
        query_vector = self._embed(model, [query])[0]
        scored: list[SearchResult] = []
        for item in self._items:
            score = _cosine_similarity(query_vector, item["embedding"])
            scored.append(
                SearchResult(
                    source=str(item["source"]),
                    text=str(item["text"])[: self.config.sources.max_result_chars],
                    score=score,
                )
            )
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:max_results]

    def _load_model(self):
        if self._model is not None:
            return self._model
        model_name = self.config.sources.local_embedding_model
        self._model_cache_dir.mkdir(parents=True, exist_ok=True)
        cached_candidates = self._local_model_cache_candidates(model_name)
        os.environ.setdefault("HF_HOME", str(self._model_cache_dir / "huggingface"))
        os.environ.setdefault(
            "SENTENCE_TRANSFORMERS_HOME",
            str(self._model_cache_dir / "sentence_transformers"),
        )

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers nao esta instalado; rode "
                "pip install sentence-transformers para usar SOURCE_SEARCH_BACKEND=local_embeddings."
            ) from exc

        for cache_dir in cached_candidates:
            try:
                self._model = SentenceTransformer(
                    model_name,
                    cache_folder=str(cache_dir),
                    local_files_only=True,
                )
                self._model_cache_dir = cache_dir
                return self._model
            except Exception:
                continue

        self._model = SentenceTransformer(
            model_name,
            cache_folder=str(self._model_cache_dir),
            local_files_only=False,
        )
        return self._model

    def _local_model_cache_candidates(self, model_name: str) -> list[Path]:
        candidates: list[Path] = []
        for cache_dir in (self._model_cache_dir, _default_huggingface_hub_cache()):
            if cache_dir in candidates:
                continue
            if _has_huggingface_model_cache(cache_dir, model_name):
                candidates.append(cache_dir)
        return candidates

    def _embed(self, model, texts: list[str]) -> list[list[float]]:
        vectors = model.encode(
            texts,
            batch_size=self.config.sources.embedding_batch_size,
            convert_to_numpy=False,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [
            [float(value) for value in vector]
            for vector in vectors
        ]

    def _load_embedding_cache(self) -> dict[str, Any]:
        if not self._cache_path.exists():
            return {"items": []}
        return json.loads(self._cache_path.read_text(encoding="utf-8"))

    def _save_embedding_cache(self, payload: dict[str, Any]) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _tokens(text: str) -> list[str]:
    return [match.group(0) for match in WORD_RE.finditer(_normalize_for_search(text))]


def _normalize_for_search(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return normalized.lower()


def _chunk_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text)]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if not paragraph:
            continue
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        current = paragraph[:max_chars]
    if current:
        chunks.append(current)
    return chunks


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _runtime_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return RUNTIME_DIR / path


def _default_huggingface_hub_cache() -> Path:
    explicit = os.getenv("HF_HUB_CACHE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _has_huggingface_model_cache(cache_dir: Path, model_name: str) -> bool:
    cache_name = "models--" + model_name.strip().replace("/", "--")
    model_dir = cache_dir / cache_name
    if not model_dir.exists():
        return False
    snapshots_dir = model_dir / "snapshots"
    return snapshots_dir.exists() and any(snapshots_dir.iterdir())


def _embedding_cache_key(model: str, chunk: SearchResult) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\0")
    digest.update(chunk.source.encode("utf-8"))
    digest.update(b"\0")
    digest.update(chunk.text.encode("utf-8"))
    return digest.hexdigest()


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _ascii_filename(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_name = re.sub(r"[^A-Za-z0-9._ -]+", "_", ascii_name).strip(" ._-")
    return ascii_name or "source"


class GeminiFileSearchSourceSearch(SourceSearchBackend):
    name = "gemini_file_search"

    def __init__(self, config: AppConfig):
        self.config = config
        self._cache_path = Path(config.sources.cache_dir) / "gemini_sources.json"
        self._cache: dict[str, Any] = {}
        self._store_name = config.sources.gemini_file_search_store_name
        self._local_fallback: LocalSourceSearch | None = None

    async def prepare(self) -> str:
        return await asyncio.to_thread(self._prepare_sync)

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        if self._local_fallback is not None:
            return await self._local_fallback.search(query, max_results)
        return await asyncio.to_thread(self._search_sync, query, max_results)

    def _prepare_sync(self) -> str:
        try:
            client = self._client()
        except RuntimeError as exc:
            self._local_fallback = LocalSourceSearch(self.config)
            message = asyncio.run(self._local_fallback.prepare())
            return f"{exc} Usando fallback local. {message}"

        files = [path for path in source_files(self.config.sources) if path.exists()]
        self._load_cache()
        self._store_name = self._store_name or self._cache.get("store_name")

        if not self._store_name:
            store = client.file_search_stores.create(
                config={
                    "display_name": "Realtime Unreal fontes",
                    "embedding_model": self.config.sources.gemini_embedding_model,
                }
            )
            self._store_name = _get_attr(store, "name")
            self._cache["store_name"] = self._store_name
            self._save_cache()

        uploaded = 0
        for path in files:
            fingerprint = _fingerprint(path)
            cached = self._cache.get("files", {}).get(str(path))
            if cached and cached.get("fingerprint") == fingerprint:
                continue

            mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            with path.open("rb") as file_obj:
                operation = client.file_search_stores.upload_to_file_search_store(
                    file=file_obj,
                    file_search_store_name=self._store_name,
                    config={
                        "display_name": _ascii_filename(path.name),
                        "mime_type": mime_type,
                    },
                )
            self._poll_operation(client, operation)
            self._cache.setdefault("files", {})[str(path)] = {
                "fingerprint": fingerprint,
                "uploaded_at": int(time.time()),
            }
            uploaded += 1
            self._save_cache()

        return (
            f"Gemini File Search pronto ({len(files)} arquivos, "
            f"{uploaded} novos/alterados, store={self._store_name})."
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        client = self._client()
        from google.genai import types

        prompt = (
            "Busque nas fontes anexadas e retorne somente os trechos mais relevantes "
            "para a consulta abaixo. Nao responda com conhecimento geral; use apenas "
            "os documentos. Consulta: "
            f"{query}"
        )
        response = client.models.generate_content(
            model=self.config.sources.gemini_file_search_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        file_search=types.FileSearch(
                            file_search_store_names=[self._store_name],
                        )
                    )
                ],
            ),
        )

        results = self._grounding_results(response)
        if results:
            return results[:max_results]

        text = str(_get_attr(response, "text", "") or "").strip()
        if not text:
            return []
        return [SearchResult(source=str(self._store_name), text=text[: self.config.sources.max_result_chars])]

    def _grounding_results(self, response) -> list[SearchResult]:
        metadata = _get_attr(response.candidates[0], "grounding_metadata", None) if _get_attr(response, "candidates", None) else None
        chunks = _get_attr(metadata, "grounding_chunks", []) if metadata else []
        results: list[SearchResult] = []
        for chunk in chunks:
            context = _get_attr(chunk, "retrieved_context", None)
            if context is None:
                continue
            text = str(_get_attr(context, "text", "") or "").strip()
            if not text:
                continue
            title = _get_attr(context, "title", "") or _get_attr(context, "uri", "")
            source = str(title or self._store_name)
            results.append(
                SearchResult(
                    source=source,
                    text=text[: self.config.sources.max_result_chars],
                    score=1.0,
                )
            )
        return results

    def _poll_operation(self, client, operation) -> None:
        deadline = time.time() + 180
        while not _get_attr(operation, "done", False):
            if time.time() > deadline:
                raise RuntimeError("Timeout ao indexar arquivo no Gemini File Search.")
            time.sleep(5)
            operation = client.operations.get(operation)
        error = _get_attr(operation, "error", None)
        if error:
            raise RuntimeError(f"Falha ao indexar arquivo no Gemini File Search: {error}")

    def _client(self):
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai nao esta instalado; rode pip install -r requirements.txt."
            ) from exc
        return genai.Client(api_key=self.config.gemini.api_key)

    def _load_cache(self) -> None:
        if self._cache_path.exists():
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        else:
            self._cache = {"files": {}}

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _get_attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
