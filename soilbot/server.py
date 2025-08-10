from __future__ import annotations

from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag import SoilRAG

app = FastAPI(title="SoilBot API", version="1.0.0")

# Lazy-initialize the RAG so startup is quick
_soil_rag: Optional[SoilRAG] = None

def get_rag() -> SoilRAG:
    global _soil_rag
    if _soil_rag is None:
        _soil_rag = SoilRAG()
    return _soil_rag


class AskRequest(BaseModel):
    query: str = Field(..., description="User question about soils")
    top_k: int = Field(5, ge=1, le=15, description="How many chunks to retrieve")


@app.get("/health")
async def health():
    rag = get_rag()
    return {"status": "ok", "chunks": len(rag.corpus)}


@app.post("/ask")
async def ask(body: AskRequest):
    rag = get_rag()
    result = rag.answer(body.query, top_k=body.top_k)
    return result


@app.post("/reindex")
async def reindex():
    rag = get_rag()
    rag.refresh_index()
    return {"status": "rebuilt", "chunks": len(rag.corpus)}