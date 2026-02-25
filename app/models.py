from typing import List

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    source: str
    text: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=3)


class AskResponse(BaseModel):
    answer: str
    citations: List[str]
    score: float
