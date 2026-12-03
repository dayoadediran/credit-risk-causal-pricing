"""Download and convert 2022-2024 CFPB HMDA (~40M real mortgage applications) & FRED macro data.

Converts raw multi-GB FFIEC/CFPB HMDA Snapshot ZIP archives into strongly-typed,
ZSTD-compressed Parquet files queried out-of-core by DuckDB.

Usage:
    python scripts/download_real_data.py --years 2022 2023 2024
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import duckdb

HMDA_URL_TEMPLATE = "https://files.ffiec.cfpb.gov/static-data/snapshot/{year}/{year}_public_lar_csv.zip"
FRED_SERIES = {
    "fred_unrate.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
    "fred_mortgage30.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US",
    "fred_fedfunds.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[skip] Already present: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dest), url], check=True)


def convert_year_zip_to_parquet(zip_path: Path, parquet_path: Path, tmp_dir: Path) -> int:
    """Extract HMDA CSV, clean & cast analytical columns via DuckDB, write ZSTD Parquet."""
    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV found inside {zip_path}")
        csv_name = csv_names[0]
        extracted_csv = tmp_dir / csv_name
        print(f"[extract] {zip_path.name} -> {extracted_csv.name}")
        with zf.open(csv_name) as src, open(extracted_csv, "wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)

    try:
        con = duckdb.connect(database=":memory:")
        con.execute("PRAGMA threads=4;")
        con.execute("PRAGMA memory_limit='6GB';")

        # Strongly-typed out-of-core projection & cleaning of real CFPB HMDA LAR schema
        query = f"""
        COPY (
            SELECT
                TRY_CAST(activity_year AS INTEGER) AS activity_year,
                lei,
                state_code,
                county_code,
                conforming_loan_limit,
                derived_loan_product_type,
                derived_ethnicity,
                derived_race,
                derived_sex,
                applicant_age,
                TRY_CAST(action_taken AS INTEGER) AS action_taken,
                TRY_CAST(purchaser_type AS INTEGER) AS purchaser_type,
                TRY_CAST(loan_type AS INTEGER) AS loan_type,
                TRY_CAST(loan_purpose AS INTEGER) AS loan_purpose,
                TRY_CAST(lien_status AS INTEGER) AS lien_status,
                TRY_CAST(occupancy_type AS INTEGER) AS occupancy_type,
                TRY_CAST(business_or_commercial_purpose AS INTEGER) AS business_purpose,
                TRY_CAST(reverse_mortgage AS INTEGER) AS reverse_mortgage,
                TRY_CAST(open_end_line_of_credit AS INTEGER) AS open_end_loc,
                TRY_CAST(loan_amount AS DOUBLE) AS loan_amount,
                TRY_CAST(property_value AS DOUBLE) AS property_value,
                TRY_CAST(combined_loan_to_value_ratio AS DOUBLE) AS cltv,
                TRY_CAST(income AS DOUBLE) * 1000.0 AS annual_income,
                CASE
                    WHEN debt_to_income_ratio = '<20%' THEN 16.0
                    WHEN debt_to_income_ratio = '20%-<30%' THEN 25.0
                    WHEN debt_to_income_ratio = '30%-<36%' THEN 33.0
                    WHEN debt_to_income_ratio = '50%-60%' THEN 55.0
                    WHEN debt_to_income_ratio = '>60%' THEN 65.0
                    ELSE TRY_CAST(debt_to_income_ratio AS DOUBLE)
                END AS dti_pct,
                TRY_CAST(interest_rate AS DOUBLE) AS interest_rate,
                TRY_CAST(rate_spread AS DOUBLE) AS rate_spread,
                TRY_CAST(hoepa_status AS INTEGER) AS hoepa_status,
                TRY_CAST(total_loan_costs AS DOUBLE) AS total_loan_costs,
                TRY_CAST(origination_charges AS DOUBLE) AS origination_charges,
                TRY_CAST(discount_points AS DOUBLE) AS discount_points,
                TRY_CAST(lender_credits AS DOUBLE) AS lender_credits,
                TRY_CAST(loan_term AS DOUBLE) AS loan_term_months,
                TRY_CAST(aus_1 AS INTEGER) AS aus_1,
                TRY_CAST(denial_reason_1 AS INTEGER) AS denial_reason_1,
                TRY_CAST(denial_reason_2 AS INTEGER) AS denial_reason_2,
                TRY_CAST(tract_minority_population_percent AS DOUBLE) AS tract_minority_pct,
                TRY_CAST(ffiec_msa_md_median_family_income AS DOUBLE) AS msa_median_income,
                TRY_CAST(tract_to_msa_income_percentage AS DOUBLE) AS tract_to_msa_income_pct
            FROM read_csv(
                '{extracted_csv.as_posix()}',
                header=true,
                all_varchar=true,
                strict_mode=false,
                ignore_errors=true
            )
        ) TO '{parquet_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);
        """
        con.execute(query)
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')").fetchone()[0])
        con.close()
        size_mb = parquet_path.stat().st_size / 1e6
        print(f"[done] {parquet_path.name}: {n_rows:,} rows ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
        return n_rows
    finally:
        if extracted_csv.exists():
            extracted_csv.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & convert CFPB HMDA + FRED datasets.")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024])
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    tmp_dir = raw_dir / "_tmp_extract"

    if not args.skip_download:
        for yr in args.years:
            download_file(HMDA_URL_TEMPLATE.format(year=yr), raw_dir / f"{yr}_public_lar_csv.zip")
        for fname, url in FRED_SERIES.items():
            download_file(url, raw_dir / fname)

    total_rows = 0
    for yr in args.years:
        zp = raw_dir / f"{yr}_public_lar_csv.zip"
        pq = proc_dir / f"hmda_{yr}.parquet"
        if pq.exists():
            con = duckdb.connect()
            n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq.as_posix()}')").fetchone()[0])
            con.close()
            print(f"[skip] {pq.name} already exists ({n_rows:,} rows)")
            total_rows += n_rows
        else:
            total_rows += convert_year_zip_to_parquet(zp, pq, tmp_dir)

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n=== TOTAL REAL CFPB HMDA ROWS READY IN PARQUET: {total_rows:,} ===")


if __name__ == "__main__":
    main()
