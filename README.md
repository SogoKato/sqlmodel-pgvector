# SQLModel-pgvector

[SQLModel（SQLAlchemy）とpgvectorでコサイン類似度検索やハイブリッド検索を実装してみる - Sogo.dev](https://sogo.dev/posts/2025/11/sqlmodel-pgvector)

```sql
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;
```

```shell
export HUGGING_FACE_HUB_TOKEN=YOUR_TOKEN

uv sync
uv run main.py
```
