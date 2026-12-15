"""Prepare query, item and buyer features for one point-in-time snapshot."""

import sys
import time

import duckdb

day = 86400000000


def build(d):
    t = time.time()
    cut = (d - 29) * day
    db = duckdb.connect("work/full.duckdb", read_only=True) if d == 29 else duckdb.connect()
    run = db.execute
    run(
        "SET threads=5;SET memory_limit='6GB';SET preserve_insertion_order=false;SET temp_directory='work/shared/tmp'"
    )

    def table(name, sql):
        run(f"CREATE TEMP TABLE {name} AS " + sql)
        print(
            d,
            name,
            run("select count(*) from " + name).fetchone()[0],
            round(time.time() - t),
            flush=True,
        )

    if d < 29:
        for x in ("catalog", "personal", "labels", "req", "user"):
            run(f"create temp view src_{x} as from 'work/history/d{d}_{x}.parquet'")
        table(
            "rq",
            f"""with latest as (
          select user_id,microcat_id,region_id,item_id anchor,last_view atime
          from src_personal join src_catalog using(item_id)
          where last_view>={cut - day // 4}
          qualify row_number() over(partition by user_id,microcat_id,region_id order by last_view desc,item_id)=1)
          select * from latest join src_req using(user_id,microcat_id,region_id,anchor)""",
        )
        run("create temp view cat as from src_catalog")
        run("create temp view hist as from src_user")
        run(
            "create temp view personal as select user_id,item_id,nviews nv,fav::int fav,last_seen,first_view first_v,last_view tv,contacted from src_personal"
        )
        run(f"copy (from src_labels semi join rq using(q)) to 'work/shared/y{d}.parquet'")
    else:
        table("rq", "select q,user_id,anchor,atime,microcat_id,region_id from req")
        run("create temp view cat as from pool")
        run("create temp view hist as from ui")
        run("create temp view personal as select *,tm is not null contacted from pers")
    table(
        "items",
        f"""with stats as (
      select item_id,countif(event_type='view') v7,countif(event_type='first_text_message') m7,
      countif(event_type='favorite') f7,max(event_time_offset_us) last_event,
      countif(event_type='view' and event_time_offset_us>={cut - day // 24}) v1,
      countif(event_type='favorite' and event_time_offset_us>={cut - day}) f24,
      countif(event_type='first_text_message' and event_time_offset_us>={cut - day // 8}) m3
      from 'data/history.parquet' where event_time_offset_us>={cut - day * 7} and event_time_offset_us<{cut} group by item_id)
      select item_id,microcat_id,region_id,location_id,views,msgs,coalesce(v7,0) v7,
      coalesce(m7,0) m7,coalesce(f7,0) f7,coalesce(f24,0) f24,coalesce(v1,0) v1,coalesce(m3,0) m3,
      ({cut}-last_event)/60000000.0 age_min
      from cat left join stats using(item_id) semi join rq using(microcat_id,region_id)""",
    )
    table(
        "pp",
        """select q,item_id,nv,fav,last_seen,first_v,tv,contacted,location_id
      from personal p join items i using(item_id) join rq r on p.user_id=r.user_id and i.microcat_id=r.microcat_id and i.region_id=r.region_id""",
    )
    # no_v2 uses only these shared snapshot tables.
    for name in ["rq", "pp", "items"]:
        run(f"copy {name} to 'work/shared/{name}{d}.parquet'")
    db.close()


if __name__ == "__main__":
    build(int(sys.argv[1]))
