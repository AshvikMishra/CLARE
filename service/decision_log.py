"""Append-only decision log [S6-04]: Parquet files partitioned by month, queried with DuckDB.

Each record keeps what a lender must be able to reconstruct later: the inputs, the decision and its
reasons, the model versions that made it, and the latency. Rows are buffered and written every
FLUSH_EVERY decisions (and on shutdown). The hosted demo's disk is temporary, so its log resets on
restart.
"""
import json
import threading
import time
from pathlib import Path

import pandas as pd

FLUSH_EVERY = 200


class DecisionLog:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._buf: list[dict] = []
        self._lock = threading.Lock()

    def write(self, records: list[dict]) -> None:
        ts = pd.Timestamp.now(tz="UTC")
        with self._lock:
            for r in records:
                self._buf.append({"logged_at": ts, **{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
                                                      for k, v in r.items()}})
            if len(self._buf) >= FLUSH_EVERY:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buf:
            return
        df = pd.DataFrame(self._buf)
        self._buf = []
        for month, part in df.groupby(df["logged_at"].dt.strftime("%Y-%m")):
            d = self.root / f"month={month}"
            d.mkdir(parents=True, exist_ok=True)
            part.astype({c: "string" for c in part.columns if part[c].dtype == object}).to_parquet(
                d / f"part-{time.time_ns()}.parquet", index=False)

    def summary(self) -> dict:
        self.flush()                        # include decisions still in the buffer
        files = list(self.root.glob("month=*/*.parquet"))
        if not files:
            return {"decisions": 0, "by_day": []}
        import duckdb
        q = f"""
            SELECT CAST(logged_at AS DATE) AS day, decision, COUNT(*) AS n,
                   ROUND(AVG(TRY_CAST(pd AS DOUBLE)), 4) AS mean_pd, ROUND(AVG(latency_ms), 2) AS mean_latency_ms
            FROM read_parquet('{(self.root / 'month=*' / '*.parquet').as_posix()}', union_by_name = true)
            GROUP BY 1, 2 ORDER BY 1, 2
        """
        rows = duckdb.sql(q).df()
        rows["day"] = rows["day"].astype(str)
        total = int(rows["n"].sum())
        rows = rows.astype(object).where(rows.notna(), None)      # JSON has no NaN (e.g. invalid rows have no PD)
        return {"decisions": total, "by_day": rows.to_dict("records")}
