import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.dependencies import DbSession, EncoderDep, LlmClientDep
from app.services.search_service import PostcardHit, search_postcards

router = APIRouter(prefix="/api/rag", tags=["rag"])

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = """You are a historical archivist analyzing a curated collection of U.S. historical postcards (1890-1990).
Answer the user's question using ONLY the retrieved postcard records provided below.
- Cite specific postcards inline using bracketed numbers like [1] or.
- Highlight dates, cities/states, architectural or transportation details, and historical patterns visible across the sources.
- If the retrieved records do not contain enough evidence to answer part of the question, state that clearly rather than guessing."""


class RagAskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["How did streetcars and bridges shape downtown Pittsburgh in the early 1900s?"],
    )
    state: str | None = Field(default=None, examples=["pennsylvania"])
    decade: int | None = Field(default=None, examples=[1910])
    year_min: int | None = Field(default=None, ge=1840, le=2025)
    year_max: int | None = Field(default=None, ge=1840, le=2025)
    top_k: int = Field(default=6, ge=1, le=15)


class RagAskResponse(BaseModel):
    question: str
    answer: str
    sources: list[PostcardHit]


def _format_context(hits: list[PostcardHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        location = ", ".join(p for p in [hit.city, hit.state] if p) or "Unknown location"
        date_str = str(hit.year) if hit.year else (hit.date_raw or "Unknown date")
        subjects_str = ", ".join(hit.subjects[:6]) if hit.subjects else "None listed"
        blocks.append(
            f"[{idx}] Title: {hit.title}\n"
            f"    Location: {location.title()} | Date: {date_str} (Decade: {hit.decade or 'N/A'})\n"
            f"    Subjects: {subjects_str}\n"
            f"    Similarity Score: {hit.similarity}"
        )
    return "\n\n".join(blocks)


@router.post("/ask", response_model=RagAskResponse)
async def ask_postcards(
    payload: RagAskRequest,
    db: DbSession,
    encoder: EncoderDep,
    llm: LlmClientDep,
) -> RagAskResponse:
    query_vec = encoder.encode_text(payload.question)
    hits = search_postcards(
        db=db,
        query_vec=query_vec,
        state=payload.state,
        decade=payload.decade,
        year_min=payload.year_min,
        year_max=payload.year_max,
        limit=payload.top_k,
    )

    if not hits:
        return RagAskResponse(
            question=payload.question,
            answer="No postcards matched your query and filters. Try broadening the state or decade filter.",
            sources=[],
        )

    context_block = _format_context(hits)
    user_message = (
        f"Question: {payload.question}\n\n"
        f"Retrieved Historical Postcards:\n{context_block}"
    )

    try:
        completion = await llm.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed (verify Ollama is running at localhost:11434): {exc}",
        ) from exc

    answer_text = completion.choices[0].message.content or ""
    return RagAskResponse(
        question=payload.question,
        answer=answer_text.strip(),
        sources=hits,
    )
