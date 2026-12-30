"""SQLite database for storing keyframes and their CLIP embeddings.

One row per selected keyframe per video per KFS method.  The ``features``
column holds a serialized CLIP embedding (float32 numpy array as BLOB).

Top-K retrieval is done in Python: we load all frame vectors for a
(video, method), deserialize, compute cosine similarity against the query
vector (a dot product, since vectors are L2-normalized), and return the
top-k frame indices in chronological order.
"""

import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np


def connect(db_path: str) -> sqlite3.Connection:
    """Open (creating if needed) the SQLite database and ensure the schema."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS frames (
            video_id   TEXT,
            frame_idx  INTEGER,
            timestamp  REAL,
            image_path TEXT,
            kfs_method TEXT,
            sharpness  REAL,
            trigger_score REAL,
            features   BLOB,
            PRIMARY KEY (video_id, frame_idx, kfs_method)
        )
        """
    )
    conn.commit()
    return conn


def _serialize(embedding: np.ndarray) -> bytes:
    """Serialize a float32 numpy array to bytes."""
    return embedding.astype(np.float32).tobytes()


def _deserialize(raw: bytes, dim: Optional[int] = None) -> np.ndarray:
    """Deserialize bytes back to a float32 numpy array.

    When ``dim`` is omitted, infer it from the byte length so any embedding
    dimension works (CLIP ViT-B/32 = 512, SigLIP etc.).
    """
    vec = np.frombuffer(raw, dtype=np.float32)
    if dim is None:
        return vec
    return vec.reshape(dim)


def save_frame(
    conn: sqlite3.Connection,
    video_id: str,
    frame_idx: int,
    timestamp: float,
    image_path: str,
    kfs_method: str,
    sharpness: float,
    trigger_score: float,
    features: np.ndarray,
) -> None:
    """Insert or replace one frame row with its CLIP embedding.

    Does not commit; call ``conn.commit()`` after a batch of inserts.
    """
    conn.execute(
        """
        INSERT OR REPLACE INTO frames
        (video_id, frame_idx, timestamp, image_path, kfs_method,
         sharpness, trigger_score, features)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            video_id,
            frame_idx,
            timestamp,
            image_path,
            kfs_method,
            sharpness,
            trigger_score,
            _serialize(features),
        ),
    )


def load_frames(conn: sqlite3.Connection, video_id: str, kfs_method: str) -> List[Dict[str, Any]]:
    """Load all frames for a video + method, ordered by frame_idx.

    Each row dict contains: frame_idx, timestamp, image_path, sharpness,
    trigger_score, features (numpy array).
    """
    cursor = conn.execute(
        """
        SELECT frame_idx, timestamp, image_path, sharpness, trigger_score, features
        FROM frames
        WHERE video_id = ? AND kfs_method = ?
        ORDER BY frame_idx
        """,
        (video_id, kfs_method),
    )
    rows = []
    for frame_idx, timestamp, image_path, sharpness, trigger_score, features_blob in cursor:
        rows.append(
            {
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "image_path": image_path,
                "sharpness": sharpness,
                "trigger_score": trigger_score,
                "features": _deserialize(features_blob),
            }
        )
    return rows


def load_all_frames(conn: sqlite3.Connection, video_id: str):
    """Load all frames for a video across all KFS methods."""
    cursor = conn.execute(
        """
        SELECT frame_idx, timestamp, image_path, sharpness, trigger_score,
               features, kfs_method
        FROM frames
        WHERE video_id = ?
        ORDER BY kfs_method, frame_idx
        """,
        (video_id,),
    )
    return cursor.fetchall()


def clear_video(conn: sqlite3.Connection, video_id: str, kfs_method: Optional[str] = None) -> None:
    """Delete frames for a video (optionally filtered by method)."""
    if kfs_method is None:
        conn.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
    else:
        conn.execute(
            "DELETE FROM frames WHERE video_id = ? AND kfs_method = ?",
            (video_id, kfs_method),
        )
    conn.commit()


def search_top_k(
    conn: sqlite3.Connection,
    video_id: str,
    kfs_method: str,
    query_vec: np.ndarray,
    k: int,
    dim: Optional[int] = None,
) -> List[int]:
    """Return the top-k frame indices (chronologically sorted) most similar to ``query_vec``.

    Cosine similarity is computed as a dot product (vectors are L2-normalized).
    Returns frame_idx values, sorted ascending (chronological order) for the VLM.
    Rows are always filtered by ``(video_id, kfs_method)`` so methods never
    contaminate each other even when the DB persists across methods.
    """
    rows = load_frames(conn, video_id, kfs_method)
    if not rows:
        return []

    query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    frame_vecs = np.stack(
        [r["features"].astype(np.float32).reshape(-1) for r in rows]
    )  # (N, dim)
    sims = frame_vecs @ query  # (N,)

    k = min(k, len(rows))
    top_idx = np.argsort(-sims)[:k]  # indices into rows, by similarity desc
    selected = [rows[i]["frame_idx"] for i in top_idx]
    selected.sort()  # chronological order for the VLM
    return selected
