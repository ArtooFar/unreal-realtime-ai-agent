from __future__ import annotations

import asyncio

from .registry import ToolContext


async def search_sources(
    ctx: ToolContext,
    query: str,
    max_results: int = 4,
) -> dict:
    """Busca trechos relevantes nos arquivos da pasta de fontes.

    Use quando a resposta depender de documentos, lore, regras, configuracoes,
    especificacoes ou qualquer conteudo que possa estar nos arquivos anexados.
    A ferramenta retorna apenas pequenos trechos relevantes para economizar tokens.

    Args:
        query: Pergunta ou termos de busca para localizar nas fontes.
        max_results: Numero maximo de trechos a retornar.
    """

    if ctx.source_search is None:
        return {"ok": False, "error": "Busca de fontes nao configurada."}

    timeout_seconds = ctx.source_search.config.sources.search_timeout_seconds
    print(
        "search_sources iniciou: "
        f"query={query!r} max_results={max_results} timeout={timeout_seconds}s"
    )
    try:
        result = await asyncio.wait_for(
            ctx.source_search.search(query, max_results=max_results),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        print(f"search_sources timeout apos {timeout_seconds}s: query={query!r}")
        return {
            "ok": False,
            "query": query,
            "error": f"Timeout ao buscar fontes apos {timeout_seconds:.1f}s.",
            "results": [],
        }

    print(
        "search_sources concluiu: "
        f"backend={result.get('backend')} results={len(result.get('results', []))}"
    )
    return result
