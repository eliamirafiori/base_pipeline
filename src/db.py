"""SQLite database for storing keyframes and their CLIP embeddings.

One row per selected keyframe per video per KFS method.  The ``features``
column holds a serialized CLIP embedding (float32 numpy array as BLOB).
"""

import sqlite3
from pathlib import Path
import numpy as np


def connect(db_path):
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


def _deserialize(raw: bytes, dim: int = 512) -> np.ndarray:
    """Deserialize bytes back to a float32 numpy array."""
    return np.frombuffer(raw, dtype=np.float32).reshape(dim)


def save_frame(
    conn,
    video_id: str,
    frame_idx: int,
    timestamp: float,
    image_path: str,
    kfs_method: str,
    sharpness: float,
    trigger_score: float,
    features: np.ndarray,
):
    """Insert or replace one frame row with its CLIP embedding.

    Does not commit; call conn.commit() after a batch of inserts.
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


def load_frames(conn, video_id: str, kfs_method: str):
    """Load all frames for a video + method, ordered by frame_idx."""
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


def load_all_frames(conn, video_id: str):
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


def clear_video(conn, video_id: str, kfs_method: str | None = None):
    """Delete frames for a video (optionally filtered by method)."""
    if kfs_method is None:
        conn.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
    else:
        conn.execute(
            "DELETE FROM frames WHERE video_id = ? AND kfs_method = ?",
            (video_id, kfs_method),
        )
    conn.commit()