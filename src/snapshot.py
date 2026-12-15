"""Build the full inference snapshot using only history before t=0."""

import time

import duckdb

db = duckdb.connect("work/full.duckdb")
db.execute("SET threads=5;SET memory_limit='6GB';SET preserve_insertion_order=false")


def table(name, sql):
    start = time.time()
    db.execute(f"CREATE OR REPLACE TABLE {name} AS " + sql)
    print(
        name,
        db.execute(f"SELECT count(*) FROM {name}").fetchone()[0],
        round(time.time() - start, 1),
        flush=True,
    )


table(
    "req",
    """SELECT row_number() OVER(ORDER BY request_id)::INT q,request_id,user_id,
anchor_item_id AS anchor,anchor_view_offset_us atime,microcat_id,region_id,location_id
FROM 'data/requests_extra.parquet' JOIN 'data/catalog.parquet' ON anchor_item_id=item_id""",
)
table(
    "ui",
    """SELECT user_id,item_id,countif(event_type='view')::INT nv,
bool_or(event_type='favorite')::INT fav,max(event_time_offset_us) last_seen,
min(event_time_offset_us) FILTER(event_type='view') first_v,
max(event_time_offset_us) FILTER(event_type='view') tv,
min(event_time_offset_us) FILTER(event_type='first_text_message') tm
FROM 'data/history.parquet' WHERE event_time_offset_us<0 GROUP BY user_id,item_id""",
)
table(
    "pool",
    """WITH recent AS (
 SELECT item_id,countif(event_type='view')::INT views,countif(event_type='first_text_message')::INT msgs
 FROM 'data/history.parquet' WHERE event_time_offset_us>=-86400000000 AND event_time_offset_us<0 GROUP BY item_id
), counts AS (SELECT item_id,count(tv)::INT viewers FROM ui GROUP BY item_id)
SELECT c.*,coalesce(views,0) views,coalesce(msgs,0) msgs,coalesce(viewers,0) viewers
FROM 'data/catalog.parquet' c LEFT JOIN recent USING(item_id) LEFT JOIN counts USING(item_id)
SEMI JOIN req USING(microcat_id,region_id)""",
)
table(
    "pop",
    """SELECT item_id,microcat_id,region_id,row_number() OVER
(PARTITION BY microcat_id,region_id ORDER BY msgs DESC,views DESC,item_id) pos
FROM pool QUALIFY pos<=150""",
)
table(
    "pers",
    """SELECT ui.*,microcat_id,region_id FROM ui JOIN pool USING(item_id) SEMI JOIN req USING(user_id)""",
)
table(
    "aa",
    """SELECT user_id,item_id anchor,microcat_id,region_id,first_v,tv,viewers av
FROM ui JOIN pool USING(item_id) SEMI JOIN req ON item_id=req.anchor WHERE tv IS NOT NULL""",
)
table(
    "bb",
    """SELECT user_id,item_id,microcat_id,region_id,tv,tm FROM ui JOIN pool USING(item_id)
SEMI JOIN aa USING(user_id,microcat_id,region_id) WHERE tv IS NOT NULL OR tm IS NOT NULL""",
)
print(
    db.execute("""select count(*),countif(p.tv<>r.atime),countif(p.tv is null)
from req r left join pers p on r.anchor=p.item_id and r.user_id=p.user_id""").fetchone()
)
db.close()
