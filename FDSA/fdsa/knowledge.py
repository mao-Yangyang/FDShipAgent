"""Training-only retrieval. A lab adapter may wrap a vector DB or retrieval service."""
import importlib
import json
import re
from pathlib import Path


def terms(text):
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    for chunk in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(chunk[i:i+2] for i in range(max(1,len(chunk)-1)))
    return words


def retriever(adapter=None, corpus=None):
    if adapter:
        module, name = adapter.split(":", 1)
        return getattr(importlib.import_module(module), name)
    docs = json.loads(Path(corpus).read_text())
    def retrieve(query):
        keys = terms(query)
        ranked = sorted(docs, key=lambda d: len(keys & terms(d["text"])), reverse=True)
        return [doc for doc in ranked if keys & terms(doc["text"])][:5]
    return retrieve


def evidence(retrieve, query):
    docs = retrieve(query)
    if not isinstance(docs, list):
        raise ValueError("RAG 接口应返回文档列表")
    fields = ("id", "kind", "source", "text")
    if any(not isinstance(d, dict) or not all(isinstance(d.get(k),str) and d[k] for k in fields) for d in docs):
        raise ValueError("RAG 文档需要 id、kind、source、text")
    return [{k:d[k] for k in fields} for d in docs]
