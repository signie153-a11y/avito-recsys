"""Rank up to 100 candidates from personal history, co-views and popularity."""

import sys
import time

import duckdb
import numpy as np
from catboost import CatBoostClassifier

db = duckdb.connect("work/full.duckdb", read_only=True)
db.execute(
    "SET threads=3;SET memory_limit='4GB';SET preserve_insertion_order=false; SET temp_directory='work/retrieval/tmp_v1'"
)
run = db.execute
model = CatBoostClassifier().load_model("models/i2i.cbm")
parts = 10


def batch(i):
    start = time.time()
    run(f"CREATE OR REPLACE TEMP TABLE rq AS FROM req WHERE hash(anchor)%{parts}={i}")
    # Hash by anchor so the complete neighborhood stays in one partition.
    run(f"""CREATE OR REPLACE TEMP TABLE edges AS
    SELECT anchor,item_id,count(b.tv)::INT co,
    sum(pow(2.0,-abs(a.tv-b.tv)/3600000000.0)) decay,countif(b.tm>a.first_v)::INT msg
    FROM (FROM aa WHERE hash(anchor)%{parts}={i}) a
    JOIN bb b USING(user_id,microcat_id,region_id)
    WHERE anchor<>item_id GROUP BY anchor,item_id""")
    print(
        i,
        "edges",
        run("SELECT count(*) FROM edges").fetchone(),
        round(time.time() - start),
        flush=True,
    )
    run(
        """CREATE OR REPLACE TEMP TABLE local_p AS FROM pers SEMI JOIN rq USING(user_id,microcat_id,region_id)"""
    )
    run("""CREATE OR REPLACE TEMP TABLE top_items AS
    WITH near AS (
      SELECT anchor,item_id,decay FROM edges WHERE decay>0
      QUALIFY row_number() OVER(PARTITION BY anchor ORDER BY decay DESC,item_id)<=150
    ), sources AS (
      SELECT q,item_id,0 tier,fav,last_seen, NULL val,NULL pos FROM rq JOIN local_p USING(user_id,microcat_id,region_id)
      UNION ALL SELECT q,item_id,1,NULL,NULL,decay,NULL FROM rq JOIN near USING(anchor)
      UNION ALL SELECT q,item_id,2,NULL,NULL,NULL,pos FROM rq JOIN pop USING(microcat_id,region_id)
    ), unique_items AS (
      SELECT q,item_id,min(tier) tier,max(fav) fav,max(last_seen) last_seen,max(val) val,min(pos) pos
      FROM sources GROUP BY q,item_id
    )
    SELECT q,item_id,row_number() OVER(PARTITION BY q ORDER BY tier,u.fav DESC,u.last_seen DESC,val DESC,pos,item_id) r
    FROM unique_items u JOIN rq USING(q)
    ANTI JOIN (FROM local_p WHERE tm IS NOT NULL) USING(user_id,item_id)
    WHERE anchor<>item_id QUALIFY r<=100""")
    run("""CREATE OR REPLACE TEMP TABLE enriched AS
    SELECT q,t.item_id, r, a.location_id=b.location_id AS same_location,
    p.nv AS user_anchor_views,p.fav AS user_anchor_favorite,
    coalesce(c.nv,0) AS user_candidate_views,coalesce(c.fav,0) AS user_candidate_favorite,
    coalesce(c.first_v<a.atime,false) AS candidate_viewed_before_anchor,
    coalesce(c.tv>a.atime,false) AS candidate_viewed_after_anchor,
    -a.atime/60000000.0 AS anchor_recency_min,-c.tv/60000000.0 AS candidate_recency_min,
    (c.tv-c.first_v)/60000000.0 AS candidate_span_min,
    b.views AS candidate_views_24h,b.msgs AS candidate_messages_24h,
    coalesce(e.co,0) co_views,coalesce(e.co/nullif(sqrt(1.0*d.viewers*b.viewers),0),0) cosine_similarity,
    coalesce(e.decay,0) time_weighted_score,coalesce(e.msg,0) view_to_message_count
    FROM top_items t JOIN rq a USING(q)
    JOIN local_p p ON p.user_id=a.user_id AND p.item_id=a.anchor
    LEFT JOIN local_p c ON c.user_id=a.user_id AND c.item_id=t.item_id
    JOIN pool b ON b.item_id=t.item_id JOIN pool d ON d.item_id=a.anchor
    LEFT JOIN edges e ON e.anchor=a.anchor AND e.item_id=t.item_id""")
    fields = ",".join(f"{f}::FLOAT AS {f}" for f in model.feature_names_)
    data = run("SELECT q,item_id,r," + fields + " FROM enriched").fetchnumpy()
    x = np.asfortranarray(
        np.column_stack([np.ma.filled(data[f], np.nan) for f in model.feature_names_])
    )
    x[np.isinf(x)] = np.nan
    pred = model.predict(x, prediction_type="RawFormulaVal", thread_count=4)
    assert np.isfinite(pred).all()
    import pandas as pd

    db.register(
        "sc",
        pd.DataFrame({"q": data["q"], "item_id": data["item_id"], "r": data["r"], "score": pred}),
    )
    run(f"""COPY (SELECT q,item_id,row_number() OVER(PARTITION BY q ORDER BY score DESC,r) AS pos
    FROM sc) TO 'work/retrieval/a29_{i}.parquet' (FORMAT PARQUET)""")
    db.unregister("sc")
    print(i, len(x), round(time.time() - start, 1), flush=True)


for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 0, parts):
    batch(i)
