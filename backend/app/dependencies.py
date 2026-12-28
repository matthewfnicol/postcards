from typing import Annotated

from fastapi import Depends, Request
from openai import AsyncOpenAI
from sqlalchemy.orm import Session

from app.db import get_db
from app.services.encoder import QueryEncoder


def get_encoder(request: Request) -> QueryEncoder:
    return request.app.state.encoder

def get_llm_client(request: Request) -> AsyncOpenAI:
    return request.app.state.llm_client

# Reusable Annotated dependency types
DbSession = Annotated[Session, Depends(get_db)]
EncoderDep = Annotated[QueryEncoder, Depends(get_encoder)]
LlmClientDep = Annotated[AsyncOpenAI, Depends(get_llm_client)]
