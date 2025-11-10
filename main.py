import json
from datetime import datetime
from decimal import Decimal
from enum import Enum, auto
from typing import Any, Sequence

import numpy as np
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime
from sqlmodel import Field, Session, SQLModel, create_engine, func, select


class Article(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    title: str
    content: str
    published_at: datetime = Field(sa_type=DateTime(timezone=True))
    embeddings: list[float] = Field(sa_type=Vector(768))


database_url = "postgresql+psycopg://user:password@localhost:5432/app"

engine = create_engine(database_url, echo=True)

# このスクリプトを繰り返し実行できるよう一度リセット
SQLModel.metadata.drop_all(engine)

SQLModel.metadata.create_all(engine)

embeddings = HuggingFaceEmbeddings(model_name="google/embeddinggemma-300m")


def prepare_articles_data():
    with open("data.json", "r") as f:
        articles: list[dict[str, Any]] = json.load(f)

    for article in articles:
        if "embeddings" in article:
            continue

        article["embeddings"] = embeddings.embed_documents([article["content"]])[0]

    with open("data.json", "w") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)

    return articles


def insert_articles(articles_data: list[dict[str, Any]]):
    articles = [Article(id=None, **ad) for ad in articles_data]

    with Session(engine) as session:
        session.add_all(articles)
        session.commit()


class SearchMethod(Enum):
    COSINE_SIMILARITY = auto()
    HYBRID_RRF = auto()


def select_articles(query: str, search_method: SearchMethod):
    embedding_vector = embeddings.embed_query(query)

    def ensure_embeddings_type(article: Article) -> Article:
        if isinstance(article.embeddings, np.ndarray):
            article.embeddings = article.embeddings.tolist()
        return article

    with Session(engine) as session:
        limit = 3

        match search_method.name:
            case "COSINE_SIMILARITY":
                results = cosine_similarity(session, embedding_vector, limit)
            case "HYBRID_RRF":
                results_with_score = hybrid_search_rrf(
                    session, query, embedding_vector, limit
                )
                results = [r[0] for r in results_with_score]
            case _:
                raise ValueError()
        articles = [ensure_embeddings_type(r) for r in results]

    return articles


def cosine_similarity(
    session: Session, embedding_vector: list[float], limit: int
) -> Sequence[Article]:
    statement = (
        select(Article)
        .order_by(Article.embeddings.cosine_distance(embedding_vector))
        .limit(limit)
    )
    return session.exec(statement).all()


Numeric = float | Decimal


def hybrid_search_rrf(
    session: Session,
    query_text: str,
    embedding_vector: list[float],
    limit: int,
    k: int = 60,
) -> Sequence[tuple[Article, Numeric]]:
    candidate_multiplier = 4
    semantic_limit = limit * candidate_multiplier
    keyword_limit = limit * candidate_multiplier
    keyword_similarity_threshold = 0.1

    semantic_search = (
        select(
            Article.id,
            func.rank()
            .over(order_by=Article.embeddings.cosine_distance(embedding_vector))
            .label("rank"),
        )
        .order_by(Article.embeddings.cosine_distance(embedding_vector))
        .limit(semantic_limit)
        .cte("semantic_search")
    )

    keyword_search = (
        select(
            Article.id,
            func.rank()
            .over(order_by=func.similarity(Article.content, query_text).desc())
            .label("rank"),
        )
        .where(
            func.similarity(Article.content, query_text) > keyword_similarity_threshold
        )
        .order_by(func.similarity(Article.content, query_text).desc())
        .limit(keyword_limit)
        .cte("keyword_search")
    )

    score_expr = (
        func.coalesce(1.0 / (k + semantic_search.c.rank), 0.0)
        + func.coalesce(1.0 / (k + keyword_search.c.rank), 0.0)
    ).label("score")

    statement = (
        select(
            Article,
            score_expr,
        )
        .select_from(
            semantic_search.join(
                keyword_search,
                semantic_search.c.id == keyword_search.c.id,
                isouter=True,
                full=True,
            ).join(
                Article,
                Article.id == func.coalesce(semantic_search.c.id, keyword_search.c.id),
            )
        )
        .order_by(score_expr.desc())
        .limit(limit)
    )

    return session.exec(statement).all()


def main():
    articles_data = prepare_articles_data()

    insert_articles(articles_data)

    while True:
        query = input("Query: ")
        if query.lower() == "exit":
            return

        search_method = SearchMethod(
            int(
                input(
                    f"Supported search methods\n{"\n".join([f"  [{e.value}] {e.name}" for e in SearchMethod])}\nSelect a search method: "
                )
            )
        )

        articles = select_articles(query, search_method)
        print(
            json.dumps(
                [a.title for a in articles],
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
