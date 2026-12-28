import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI

from app.routers.rag import router as rag_router
from app.routers.search import router as search_router
from app.services.encoder import QueryEncoder

BACKEND_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = BACKEND_ROOT / "data" / "postcards" / "images"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.encoder = QueryEncoder()
    app.state.llm_client = AsyncOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
    )
    yield
    await app.state.llm_client.close()
    del app.state.encoder


app = FastAPI(
    title="Historical Postcards Multimodal RAG API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")

app.include_router(search_router)
app.include_router(rag_router)
