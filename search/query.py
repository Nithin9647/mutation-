# search/query.py
import json
import logging
from typing import List, Dict

from app.settings import settings
from app.schemas.page_output import PageOutput

log = logging.getLogger(__name__)

def _sqlite_search(query: str) -> List[Dict]:
    import sqlite3
    conn = sqlite3.connect(str(settings.SQLITE_DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.execute(
        "SELECT content FROM pages WHERE pages MATCH ?",
        (query,)
    )
    rows = [json.loads(row["content"]) for row in cur.fetchall()]
    conn.close()
    return rows


def _elastic_search(query: str) -> List[Dict]:
    from elasticsearch import Elasticsearch
    es = Elasticsearch(settings.ELASTIC_URL or "http://localhost:9200")
    resp = es.search(
        index="ocr_pages",
        body={"query": {"match": {"content": query}}, "size": 100}
    )
    return [hit["_source"] for hit in resp["hits"]["hits"]]


def search_documents(query: str) -> List[PageOutput]:
    """
    Full‑text search over the indexed JSON pages.
    Returns a list of `PageOutput` Pydantic objects.
    """
    if settings.SEARCH_BACKEND == "elastic":
        raw = _elastic_search(query)
    else:
        raw = _sqlite_search(query)

    results = [PageOutput.model_validate(item) for item in raw]
    log.info(f"Search for '{query}' returned {len(results)} pages")
    return results
