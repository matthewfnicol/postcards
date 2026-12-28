from typing import Annotated
from app.dependencies import DbSession, EncoderDep
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Postcard
from app.services.encoder import QueryEncoder, get_encoder
from app.services.search_service import PostcardHit, search_postcards

router = APIRouter(prefix="/api/search", tags=["search"])

# --- Pydantic Schemas ---
class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300, examples=["snowy main street with trolleys"])
    state: str | None = Field(default=None, examples=["pennsylvania"])
    decade: int | None = Field(default=None, examples=[1910])
    year_min: int | None = Field(default=None, ge=1840, le=2025)
    year_max: int | None = Field(default=None, ge=1840, le=2025)
    limit: int = Field(default=12, ge=1, le=50)



class SearchResponse(BaseModel):
    count: int
    results: list[PostcardHit]



# --- Endpoints ---
@router.post("/text", response_model=SearchResponse)
def search_by_text(
    payload: TextSearchRequest,
    db: DbSession,
    encoder: EncoderDep,
) -> SearchResponse:
    query_vec = encoder.encode_text(payload.query)
    hits = search_postcards(
        db=db,
        query_vec=query_vec,
        state=payload.state,
        decade=payload.decade,
        year_min=payload.year_min,
        year_max=payload.year_max,
        limit=payload.limit,
    )
    return SearchResponse(count=len(hits), results=hits)

@router.post("/image", response_model=SearchResponse)
async def search_by_image(
    db: Annotated[Session, Depends(get_db)],
    encoder: Annotated[QueryEncoder, Depends(get_encoder)],
    file: UploadFile = File(...),
    state: str | None = Form(default=None),
    decade: int | None = Form(default=None),
    limit: int = Form(default=12),
) -> SearchResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    query_vec = encoder.encode_image(image_bytes)
    hits = search_postcards(
        db=db,
        query_vec=query_vec,
        state=state,
        decade=decade,
        limit=min(max(limit, 1), 50),
    )
    return SearchResponse(count=len(hits), results=hits)
