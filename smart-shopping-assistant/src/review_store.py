"""Disk-backed review storage for multi-million-row Digikala CSV datasets.

The full review CSV is never loaded into RAM. SQLite stores the rows and provides
indexed, product-scoped retrieval plus pre-aggregated product statistics.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Callable

import pandas as pd

from .data import prepare_data, normalize_recommendation_series

REVIEW_COLUMNS = [
    "id", "product_id", "title", "body", "rate",
    "recommendation_status", "advantages", "disadvantages",
]


class ReviewStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser().resolve()
        if not self.db_path.is_file():
            raise FileNotFoundError(f"پایگاه داده نظرات پیدا نشد: {self.db_path}")
        self._connection = None

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        db_path: str | Path,
        *,
        chunksize: int = 100_000,
        force_rebuild: bool = False,
        progress: Callable[[int], None] | None = None,
    ) -> "ReviewStore":
        csv_path = Path(csv_path).expanduser().resolve()
        db_path = Path(db_path).expanduser().resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"فایل نظرات پیدا نشد: {csv_path}")
        if chunksize < 1:
            raise ValueError("chunksize باید حداقل ۱ باشد.")

        source_size = csv_path.stat().st_size
        source_mtime = csv_path.stat().st_mtime_ns
        if db_path.is_file() and not force_rebuild:
            try:
                conn = sqlite3.connect(str(db_path))
                row = conn.execute(
                    "SELECT source_size, source_mtime FROM store_metadata LIMIT 1"
                ).fetchone()
                conn.close()
                if row == (source_size, source_mtime):
                    return cls(db_path)
            except sqlite3.Error:
                pass

        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-100000")  # about 100 MB
            conn.execute("""
                CREATE TABLE reviews (
                    id INTEGER PRIMARY KEY,
                    product_id INTEGER NOT NULL,
                    title TEXT,
                    body TEXT,
                    rate REAL,
                    recommendation_status TEXT,
                    recommendation_normalized TEXT,
                    advantages TEXT,
                    disadvantages TEXT
                )
            """)
            insert_sql = """
                INSERT OR REPLACE INTO reviews
                (id, product_id, title, body, rate, recommendation_status, recommendation_normalized, advantages, disadvantages)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            total = 0
            dtype = {
                "id": "Int64", "product_id": "Int64", "rate": "float32",
                "title": "string", "body": "string",
                "recommendation_status": "string", "advantages": "string", "disadvantages": "string",
            }
            for chunk in pd.read_csv(
                csv_path,
                usecols=lambda col: col in REVIEW_COLUMNS,
                dtype=dtype,
                chunksize=chunksize,
                low_memory=False,
            ):
                missing = set(REVIEW_COLUMNS) - set(chunk.columns)
                if missing:
                    raise ValueError(f"ستون‌های ضروری فایل نظرات موجود نیستند: {sorted(missing)}")
                chunk = chunk[REVIEW_COLUMNS].dropna(subset=["id", "product_id"])
                chunk["recommendation_normalized"] = normalize_recommendation_series(
                    chunk["recommendation_status"]
                )
                chunk["id"] = pd.to_numeric(chunk["id"], errors="coerce")
                chunk["product_id"] = pd.to_numeric(chunk["product_id"], errors="coerce")
                chunk = chunk.dropna(subset=["id", "product_id"])
                # Convert nulls column-wise, then stream tuples directly into SQLite.
                # Avoid building a second Python list containing 100k large text rows.
                chunk["id"] = chunk["id"].astype("int64")
                chunk["product_id"] = chunk["product_id"].astype("int64")
                ordered_columns = [
                    "id", "product_id", "title", "body", "rate",
                    "recommendation_status", "recommendation_normalized",
                    "advantages", "disadvantages",
                ]
                chunk = chunk[ordered_columns].astype(object).where(
                    pd.notna(chunk[ordered_columns]), None
                )

                def records():
                    for row in chunk.itertuples(index=False, name=None):
                        yield (
                            int(row[0]), int(row[1]), row[2], row[3],
                            float(row[4]) if row[4] is not None else None,
                            row[5], row[6], row[7], row[8],
                        )

                batch_count = len(chunk)
                conn.executemany(insert_sql, records())
                total += batch_count
                conn.commit()
                if progress:
                    progress(total)

            conn.execute("CREATE INDEX idx_reviews_product_id ON reviews(product_id)")
            conn.execute("CREATE TABLE store_metadata (source_size INTEGER, source_mtime INTEGER, row_count INTEGER)")
            actual_rows = int(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
            conn.execute(
                "INSERT INTO store_metadata VALUES (?, ?, ?)",
                (source_size, source_mtime, actual_rows),
            )
            conn.execute("""
                CREATE TABLE product_review_stats AS
                SELECT
                    product_id,
                    COUNT(*) AS review_count,
                    AVG(rate) AS average_review_rating,
                    SUM(CASE WHEN recommendation_normalized = 'recommended' THEN 1 ELSE 0 END) AS recommended_count,
                    SUM(CASE WHEN recommendation_normalized = 'not_recommended' THEN 1 ELSE 0 END) AS not_recommended_count
                FROM reviews
                GROUP BY product_id
            """)
            conn.execute("CREATE UNIQUE INDEX idx_product_review_stats_id ON product_review_stats(product_id)")
            conn.commit()
        except Exception:
            conn.close()
            if db_path.exists():
                db_path.unlink()
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return cls(db_path)

    def _conn(self):
        if self._connection is None:
            self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        return self._connection

    @property
    def row_count(self) -> int:
        return int(self._conn().execute("SELECT row_count FROM store_metadata LIMIT 1").fetchone()[0])

    def product_review_stats(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT product_id, review_count, average_review_rating, recommended_count, not_recommended_count FROM product_review_stats",
            self._conn(),
        )

    def get_product_stats(self, product_id: int) -> dict:
        product_id = int(product_id)
        row = self._conn().execute("""
            SELECT review_count, average_review_rating, recommended_count, not_recommended_count
            FROM product_review_stats WHERE product_id = ?
        """, (product_id,)).fetchone()
        if row is None:
            raise ValueError(f"برای محصول با شناسه {product_id} نظری در داده وجود ندارد.")
        review_count, average_rating, recommended, not_recommended = row
        decided = int(recommended or 0) + int(not_recommended or 0)
        # Statistics need only a compact evidence sample, not every review ID.
        ids = [int(x[0]) for x in self._conn().execute(
            "SELECT id FROM reviews WHERE product_id = ? ORDER BY id LIMIT 30", (product_id,)
        ).fetchall()]
        return {
            "product_id": product_id,
            "review_count": int(review_count),
            "average_rating": float(average_rating) if average_rating is not None else None,
            "recommended_count": int(recommended or 0),
            "not_recommended_count": int(not_recommended or 0),
            "recommendation_rate": (int(recommended or 0) / decided * 100) if decided else None,
            "review_ids": ids,
        }

    def get_product_reviews(self, product_id: int) -> pd.DataFrame:
        raw = pd.read_sql_query(
            "SELECT id, product_id, title, body, rate, recommendation_status, advantages, disadvantages FROM reviews WHERE product_id = ? ORDER BY id",
            self._conn(), params=(int(product_id),),
        )
        if raw.empty:
            raise ValueError(f"محصول با شناسه {product_id} در داده نظرات وجود ندارد.")
        return prepare_data(raw, parse_lists=True, build_search_text=True, copy=False)

    def get_reviews_for_product_ids(self, product_ids) -> pd.DataFrame:
        ids = sorted({int(x) for x in product_ids})
        if not ids:
            return pd.DataFrame(columns=["id", "product_id", "title", "body", "rate", "recommendation_status", "advantages", "disadvantages", "advantages_list", "disadvantages_list", "advantages_text", "disadvantages_text", "search_text", "recommendation_normalized"])
        conn = self._conn()
        conn.execute("DROP TABLE IF EXISTS temp.selected_product_ids")
        conn.execute("CREATE TEMP TABLE selected_product_ids (product_id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO selected_product_ids VALUES (?)", [(x,) for x in ids])
        raw = pd.read_sql_query("""
            SELECT r.id, r.product_id, r.title, r.body, r.rate, r.recommendation_status, r.advantages, r.disadvantages
            FROM reviews r INNER JOIN selected_product_ids s ON r.product_id = s.product_id
            ORDER BY r.product_id, r.id
        """, conn)
        if raw.empty:
            return prepare_data(raw, parse_lists=True, build_search_text=True, copy=False)
        return prepare_data(raw, parse_lists=True, build_search_text=True, copy=False)

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
