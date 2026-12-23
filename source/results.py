"""Results I/O and summarization for the KFS evaluation pipeline.

Writes one row per (session, method, top_k, video_id, question_id) to CSV,
and can summarize results.csv grouped by method (and/or top_k) with
directional arrows (↑ higher is better, ↓ lower is better).
"""

import csv
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any

_NUMERIC_COLS = ["accuracy", "avg_kfs", "keep_pct", "ms_per_frame", "diversity", "runtime_sec"]

# Arrow meaning:  ↑ = higher is better   ↓ = lower is better
_METRIC_DIRECTION = {
    "accuracy": True,      # higher = better
    "avg_kfs": False,      # fewer keyframes = more efficient
    "keep_pct": False,     # lower compression = better
    "ms_per_frame": False, # lower = faster
    "diversity": True,     # higher = more diverse viewpoints
    "runtime_sec": False,  # lower = faster
}


def arrow(col: str) -> str:
    """Return an up/down arrow suffix for a metric column."""
    if col in _METRIC_DIRECTION:
        return " ↑" if _METRIC_DIRECTION[col] else " ↓"
    return ""


DEFAULT_FIELDNAMES = [
    "session_id", "method", "top_k", "video_id", "question_id", "question_type",
    "prediction", "ground_truth", "accuracy", "avg_kfs", "keep_pct",
    "ms_per_frame", "diversity", "runtime_sec", "selected_frame_indices",
]


def write_results(rows: List[Dict[str, Any]], out_path: str,
                  fieldnames: List[str] = None) -> None:
    """Write list of row dicts to CSV."""
    fieldnames = fieldnames or DEFAULT_FIELDNAMES
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_results(csv_path: str) -> List[Dict[str, str]]:
    """Read a results.csv file into a list of row dicts (strings)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"results.csv not found: {csv_path}")
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for r in reader:
            rows.append(r)
    return rows


def summarize(results: List[Dict[str, Any]], group_by: str = "method,top_k") -> List[Dict[str, Any]]:
    """Group results and average numeric columns.

    Args:
        results: List of row dicts (from read_results or write_results output).
        group_by: Comma-separated column(s) to group by (default: "method,top_k").

    Returns:
        List of summary dicts, one per group, with averaged numeric metrics
        and a ``n_questions`` count.
    """
    group_cols = [c.strip() for c in group_by.split(",")]
    groups = defaultdict(list)
    for r in results:
        key = tuple(r.get(c, "") for c in group_cols)
        groups[key].append(r)

    summary_rows = []
    for key, group_rows in groups.items():
        n = len(group_rows)
        agg = {}
        for i, col in enumerate(group_cols):
            agg[col] = key[i]
        for col in _NUMERIC_COLS:
            vals = [float(r[col]) for r in group_rows if col in r and r[col] not in ("", None)]
            agg[col] = sum(vals) / len(vals) if vals else 0.0
        agg["n_questions"] = n
        summary_rows.append(agg)

    # Sort by first group col then accuracy desc for stable, useful ordering
    sort_col = group_cols[0] if group_cols else "accuracy"
    try:
        summary_rows.sort(key=lambda r: (str(r.get(sort_col, "")), -float(r.get("accuracy", 0.0))))
    except (ValueError, TypeError):
        pass
    return summary_rows


def print_summary(summary_rows: List[Dict[str, Any]], group_desc: str = "") -> None:
    """Print a grouped summary table with directional arrows."""
    if not summary_rows:
        print("[summarize] No rows to summarize.")
        return

    group_cols = [k for k in summary_rows[0].keys() if k not in _NUMERIC_COLS and k != "n_questions"]
    display_cols = group_cols + ["n_questions"] + _NUMERIC_COLS

    header_cells = {col: f"{col}{arrow(col)}" for col in display_cols}
    widths = {col: len(str(col)) for col in display_cols}
    for r in summary_rows:
        for col in display_cols:
            widths[col] = max(widths[col], len(str(r.get(col, ""))))

    def fmt_row(cells):
        return " | ".join(str(cells[col]).ljust(widths[col]) for col in display_cols)

    total = sum(int(r.get("n_questions", 0)) for r in summary_rows)
    title = f"Summary by {group_desc}" if group_desc else "Summary"
    print(f"\n{title}: ({total} individual results, {len(summary_rows)} groups)")
    print(fmt_row(header_cells))
    print("-" * len(fmt_row({col: "-" * widths[col] for col in display_cols})))
    for r in summary_rows:
        print(fmt_row(r))
    print()

    # Highlight best by accuracy
    if summary_rows:
        best = max(summary_rows, key=lambda r: float(r.get("accuracy", 0.0)))
        best_key = " + ".join(str(best[c]) for c in group_cols)
        print(
            f"Best {group_desc} by accuracy↑: {best_key} "
            f"(accuracy={best['accuracy']:.4f}, n={best['n_questions']})"
        )


def summarize_csv(csv_path: str, group_by: str = "method,top_k") -> None:
    """Convenience: read results.csv, summarize, and print."""
    results = read_results(csv_path)
    summary = summarize(results, group_by=group_by)
    group_desc = " + ".join([c.strip() for c in group_by.split(",")])
    print_summary(summary, group_desc=group_desc)
