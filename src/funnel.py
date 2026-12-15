"""Rolling validation of the contact funnel on historical candidate lists."""

import gc
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

DAY = 86_400_000_000
TRAIN = Path("work/fitted")


def label_engagement(db, d):
    # A includes M even if no corresponding view was logged. Both are labels.
    cut = (d - 29) * DAY
    db.execute(f"""copy (with future_views as (
        select distinct q,item_id from 'data/history.parquet'
        join 'work/shared/rq{d}.parquet' using(user_id)
        where event_time_offset_us>={cut} and event_time_offset_us<{cut + DAY}
          and event_type='view')
        select x.*,(target=1 or f.item_id is not null)::tinyint engaged
        from 'work/retrieval/x{d}.parquet' x left join future_views f using(q,item_id)
        order by q,item_id) to '{TRAIN}/engaged{d}.parquet'""")


def frame(db, d):
    return db.execute(f"from '{TRAIN}/engaged{d}.parquet' order by q,item_id").df()


def classifier(x, y):
    return CatBoostClassifier(
        iterations=100,
        depth=5,
        learning_rate=0.13,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    ).fit(x, y)


def fit(db, days):
    rows = pd.concat([frame(db, d) for d in days], ignore_index=True)
    names = list(rows.columns[3:-1])
    assert not set(names) & {"q", "user_id", "item_id", "engaged", "target"}
    positive = rows.engaged == 1
    assert (rows.target <= rows.engaged).all()
    interest = classifier(rows[names], rows.engaged)
    contact = classifier(rows.loc[positive, names], rows.target[positive])
    return interest, contact


def evaluate(db, d, pred):
    # Normalize with all positives, including those outside the retrieved 100.
    # Start with truth so queries with no hits still contribute zero.
    db.register("pred", pred)
    try:
        return db.execute(f"""with truth as (
              select q,count(*) n from 'work/shared/y{d}.parquet' group by q),
            denom as (
              select q,n,sum(1/log2(i+1)) ideal from truth cross join range(1,11) t(i)
              where i<=n group by q,n),
            ranked as (
              select q,target,row_number() over(partition by q order by score desc,item_id) pos from pred),
            stats as (
              select q,sum(target) hits,sum(if(pos<=10,target/log2(pos+1),0)) dcg
              from ranked group by q)
            select {d} as cutoff,q,user_id,coalesce(hits,0)/n recall,
              coalesce(dcg,0)/ideal ndcg
            from denom join 'work/shared/rq{d}.parquet' using(q)
            left join stats using(q) order by q""").df()
    finally:
        db.unregister("pred")


def backtest(db, d):
    days = range(max(24, d - 3), d)
    interest, contact = fit(db, days)
    x = frame(db, d)
    pred = x[["q", "item_id", "target"]].copy()
    inputs = x[interest.feature_names_]
    pred["score"] = (
        interest.predict_proba(inputs, thread_count=4)[:, 1]
        * contact.predict_proba(inputs, thread_count=4)[:, 1]
    )
    assert np.isfinite(pred.score).all()
    return evaluate(db, d, pred)


if __name__ == "__main__":
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    for d in range(24, 29):
        label_engagement(db, d)
    scores = []
    for d in [26, 27, 28]:
        scores.append(backtest(db, d))
        gc.collect()
    table = pd.concat(scores, ignore_index=True)
    print(table.groupby("cutoff")[["recall", "ndcg"]].mean())
    print("Pooled", len(table), table[["recall", "ndcg"]].mean())
    db.register("table_data", table)
    db.execute("copy table_data to 'work/fitted/validation.parquet'")
    interest, contact = fit(db, range(24, 29))
    interest.save_model(str(TRAIN / "interest.cbm"))
    contact.save_model(str(TRAIN / "contact.cbm"))
