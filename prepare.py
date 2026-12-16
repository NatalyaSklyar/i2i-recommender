"""Lossless ID compression. No event statistics or activity filters at this stage."""

import hashlib
import json
import time
from pathlib import Path

import duckdb
import numpy as np

FILES = ("ids.bin", "events.bin", "active.bin", "query.bin")


def input_signature(data, names):
    signature = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for name in names:
        path = (data / f"{name}.parquet").resolve()
        info = path.stat()
        signature[name] = [str(path), info.st_size, info.st_mtime_ns]
    return signature


def cache_is_current(manifest, source):
    if not manifest.exists():
        return False
    previous = json.loads(manifest.read_text())
    if previous["source"] != source:
        return False
    for name in FILES:
        path = manifest.parent / name
        if not path.is_file() or path.stat().st_size != previous["size"][name]:
            return False
    return True


def prepare(data: Path, work: Path, threads, extra=False):
    work.mkdir(parents=True, exist_ok=True)
    names = ("catalog", "history", "requests_extra" if extra else "requests")
    source = input_signature(data, names)
    manifest = work / "inputs.json"
    if cache_is_current(manifest, source):
        print("Reusing prepared inputs")
        return

    db = duckdb.connect(config={"threads": threads, "memory_limit": "8GB"})
    start = time.monotonic()
    for name in names:
        view = "queries" if name.startswith("requests") else name
        db.read_parquet(str(data / (name + ".parquet"))).create_view(view)

    def export(name, sql):
        db.execute(sql)
        with (work / f"{name}.part").open("wb") as file:
            while len(chunk := db.fetch_df_chunk(128)):
                if chunk.isna().any().any():
                    raise ValueError(f"{name}: unexpected NULL")
                np.ascontiguousarray(chunk.to_numpy(), dtype="=i4").tofile(file)
        print(f"{time.monotonic() - start:.1f}s {name}", flush=True)

    db.execute("""
        create table ids as
        select item_id, cast(row_number() over(order by item_id) - 1 as int) as idx
        from (select item_id from catalog union select item_id from history);
        create table groups_map as
        with pairs as (
            select distinct microcat_id, coalesce(region_id,0) r from history
            union select distinct microcat_id, coalesce(region_id,0) r from catalog
        )
        select microcat_id, r,
            (dense_rank() over(order by microcat_id) * 256 +
            case when r=0 then 0 else dense_rank() over(order by r) end)::int g
        from pairs;
    """)
    if not db.execute(
        "select count(distinct r)<256 and max(g)<65536 from groups_map"
    ).fetchone()[0]:
        raise ValueError("Too many regions or categories for the group code")
    bad = db.execute("""
        select count(*) from history
        where event_time_offset_us%1000000<>0 or event_time_offset_us>=0
        or event_type not in ('view','favorite','first_text_message') or region_id=0
    """).fetchone()[0]
    if bad:
        raise ValueError(f"{bad} invalid events or unexpected subsecond times")
    if db.execute("select count(*) from catalog where region_id=0").fetchone()[0]:
        raise ValueError("Region code zero is reserved for missing metadata")
    if db.execute("""
        select count(*) from queries
        where anchor_view_offset_us%1000000<>0 or anchor_view_offset_us>=0
    """).fetchone()[0]:
        raise ValueError("Unexpected anchor times")
    export("ids", "select item_id from ids order by idx")
    export(
        "active",
        """
        select idx,g,location_id from catalog join ids using(item_id)
        join groups_map on groups_map.microcat_id=catalog.microcat_id and r=coalesce(catalog.region_id,0)
    """,
    )
    export(
        "query",
        """
        select user_id, idx, (anchor_view_offset_us//1000000)::int,
               (row_number() over(order by request_id)-1)::int as num
        from queries join ids on anchor_item_id=item_id order by user_id, idx
    """,
    )
    export(
        "events",
        """
        select user_id,idx,(event_time_offset_us//1000000)::int as t,
          (case event_type when 'view' then 0 when 'favorite' then 1
            when 'first_text_message' then 2 end)::int as kind, g, location_id
        from history join ids using(item_id)
        join groups_map on groups_map.microcat_id=history.microcat_id
                          and r=coalesce(history.region_id,0)
        order by user_id, t desc, idx desc, kind desc
    """,
    )
    db.close()
    for f in FILES:
        final = work / f
        part = final.with_suffix(".part")
        part.replace(final)
    meta = {"source": source, "size": {f: (work / f).stat().st_size for f in FILES}}
    manifest.with_suffix(".part").write_text(json.dumps(meta, indent=2))
    manifest.with_suffix(".part").replace(manifest)
