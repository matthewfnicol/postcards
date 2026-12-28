from pathlib import Path
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Postcard


class PostcardHit(BaseModel):
    item_id: str
    title: str
    image_url: str
    source_url: str
    state: str | None
    city: str | None
    year: int | None
    decade: int | None
    date_raw: str | None
    subjects: list[str]
    similarity: float


def search_postcards(
    db: Session,
    query_vec: list[float],
    state: str | None = None,
    decade: int | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    limit: int = 8,
) -> list[PostcardHit]:
    distance_expr = Postcard.embedding.cosine_distance(query_vec).label("distance")
    stmt = select(Postcard, distance_expr)

    if state:
        stmt = stmt.where(Postcard.state == state.lower().strip())
    if decade is not None:
        stmt = stmt.where(Postcard.decade == decade)
    if year_min is not None:
        stmt = stmt.where(Postcard.year >= year_min)
    if year_max is not None:
        stmt = stmt.where(Postcard.year <= year_max)

    stmt = stmt.order_by(distance_expr).limit(limit)
    rows = db.execute(stmt).all()

    hits: list[PostcardHit] = []
    for postcard, distance in rows:
        filename = Path(postcard.image_path).name
        hits.append(
            PostcardHit(
                item_id=postcard.item_id,
                title=postcard.title,
                image_url=f"/images/{filename}",
                source_url=postcard.source_url,
                state=postcard.state,
                city=postcard.city,
                year=postcard.year,
                decade=postcard.decade,
                date_raw=postcard.date_raw,
                subjects=postcard.subjects or [],
                similarity=round(max(0.0, 1.0 - float(distance)), 4),
            )
        )
    return hits
