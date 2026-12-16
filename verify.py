"""Verify both submissions using only the source Parquets and the CSVs."""

import argparse
import json
from pathlib import Path

import duckdb


def reject(db, sql, message):
    row = db.execute(sql + " LIMIT 1").fetchone()
    if row is not None:
        raise ValueError(f"{message} — {row}")


def read_answer(db, path, table, requests):
    size = path.stat().st_size
    if table == "main_answer" and size > 5_000_000:
        raise ValueError(f"{path.name} exceeds 5 MB")
    with path.open(encoding="utf-8") as f:
        if f.readline().rstrip("\n") != "request_id,item_ids":
            raise ValueError(f"{path.name} must start with request_id,item_ids")
        lines = sum(1 for _ in f)
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE raw_csv AS
        SELECT request_id, coalesce(item_ids, '') AS items
        FROM read_csv(?, auto_detect=false, header=true, strict_mode=true,
            delim=',', columns={'request_id':'VARCHAR', 'item_ids':'VARCHAR'})
    """,
        [str(path)],
    )
    reject(
        db,
        """
        SELECT request_id FROM raw_csv
        WHERE NOT regexp_full_match(items, '(-?[0-9]+( -?[0-9]+){0,9})?')
    """,
        f"{path.name} invalid list of up to 10 item IDs",
    )
    db.execute(f"""
        CREATE TEMP TABLE {table} AS
        SELECT request_id,
               CASE WHEN items = '' THEN [] ELSE string_split(items, ' ')::BIGINT[] END AS ids
        FROM raw_csv
    """)
    reject(
        db,
        f"""
        SELECT request_id FROM {table} WHERE len(ids) != list_unique(ids)
    """,
        f"{path.name} duplicate item",
    )
    reject(
        db,
        f"""
        SELECT request_id FROM {table} GROUP BY request_id HAVING count(*) > 1
    """,
        f"{path.name} duplicate request",
    )
    reject(
        db,
        f"""
        SELECT request_id FROM {table} a FULL JOIN {requests} r USING (request_id)
        WHERE a.request_id IS NULL OR r.request_id IS NULL
    """,
        f"{path.name} missing or unknown request",
    )
    rows, short, empty = db.execute(f"""
        SELECT count(*), count(*) FILTER (len(ids) < 10), count(*) FILTER (len(ids) = 0)
        FROM {table}
    """).fetchone()
    if rows != lines:
        raise ValueError(f"{path.name} expected one line per request")
    return {"rows": rows, "short": short, "empty": empty, "bytes": size}


def verify(data: Path, output: Path):
    with duckdb.connect() as db:
        db.execute("SET threads = 4")
        for name in ("catalog", "history", "requests", "requests_extra"):
            db.read_parquet(str(data / f"{name}.parquet")).create_view(name)
        report = {
            "answer.csv": read_answer(
                db, output / "answer.csv", "main_answer", "requests"
            ),
            "answer_extra.csv": read_answer(
                db, output / "answer_extra.csv", "extra_answer", "requests_extra"
            ),
        }
        # Prove the main file is a subset before checking both in a single pass.
        reject(
            db,
            """
            SELECT request_id FROM requests ANTI JOIN requests_extra
            USING (request_id, user_id, anchor_item_id, anchor_view_offset_us)
        """,
            "Inconsistent source requests",
        )
        reject(
            db,
            """
            SELECT request_id FROM main_answer a JOIN extra_answer x USING (request_id)
            WHERE a.ids != x.ids
        """,
            "The ranked lists differ for the same request",
        )
        db.execute("""
            CREATE TEMP TABLE predictions AS
            SELECT request_id, user_id, anchor_item_id, microcat_id, region_id, ids
            FROM requests_extra JOIN extra_answer USING (request_id)
            LEFT JOIN catalog ON anchor_item_id = item_id
        """)
        reject(
            db,
            """
            SELECT request_id FROM predictions WHERE microcat_id IS NULL OR region_id IS NULL
        """,
            "Missing anchor metadata",
        )
        db.execute("""
            CREATE TEMP TABLE blocked AS
            SELECT DISTINCT user_id, item_id FROM history WHERE event_type = 'first_text_message'
        """)
        reject(
            db,
            """
            WITH proposed AS (
                SELECT request_id, user_id, anchor_item_id, microcat_id, region_id, unnest(ids) AS item_id
                FROM predictions
            )
            SELECT p.request_id, p.item_id,
                   CASE WHEN p.item_id = p.anchor_item_id THEN 'anchor'
                        WHEN c.item_id IS NULL THEN 'outside catalog'
                        WHEN b.item_id IS NOT NULL THEN 'already contacted'
                        WHEN p.microcat_id IS DISTINCT FROM c.microcat_id THEN 'microcategory'
                        WHEN p.region_id IS DISTINCT FROM c.region_id THEN 'region'
                   END AS violation
            FROM proposed p LEFT JOIN catalog c USING (item_id)
            LEFT JOIN blocked b USING (user_id, item_id)
            WHERE violation IS NOT NULL
        """,
            "Ineligible item",
        )
        if report["answer_extra.csv"]["short"]:
            reject(
                db,
                """
                WITH short AS (SELECT * FROM predictions WHERE len(ids) < 10),
                sizes AS (SELECT microcat_id, region_id, count(*) AS n FROM catalog GROUP BY ALL),
                exclusions AS (
                    SELECT request_id, count(*) AS contacts FROM short
                    JOIN blocked USING (user_id)
                    JOIN catalog USING (item_id, microcat_id, region_id)
                    WHERE item_id != anchor_item_id GROUP BY request_id
                )
                SELECT request_id, len(ids), n - 1 - coalesce(contacts, 0) AS available
                FROM short JOIN sizes USING (microcat_id, region_id)
                LEFT JOIN exclusions USING (request_id)
                WHERE len(ids) != available
            """,
                "Too few recommendations",
            )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.output), indent=2))
