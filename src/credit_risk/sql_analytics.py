"""DuckDB SQL Analytics runner for executive credit risk diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import pandas as pd


def run_sql_diagnostics(
    applications: pd.DataFrame,
    loan_panel: pd.DataFrame,
    sql_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Execute all analytical SQL scripts against in-memory DuckDB tables."""
    con = duckdb.connect(database=":memory:")
    con.register("applications", applications)
    con.register("loan_panel", loan_panel)

    results: Dict[str, pd.DataFrame] = {}
    for sql_file in sorted(sql_dir.glob("0*.sql")):
        query = sql_file.read_text(encoding="utf-8")
        results[sql_file.stem] = con.execute(query).df()

    con.close()
    return results
