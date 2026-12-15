"""Three past days per CatBoost model. No ids or generator ranks in its inputs."""

import sys

import duckdb
import numpy as np
from catboost import CatBoostClassifier, Pool

db = duckdb.connect()
db.execute("SET threads=3; SET memory_limit='2GB'; SET temp_directory='.tmp27'")


def file(d):
    return f"work/history/train_day{d}.parquet"


fields = [
    r[0]
    for r in db.execute(f"DESCRIBE FROM '{file(21)}'").fetchall()
    if r[0]
    not in {
        "request_id",
        "user_id",
        "candidate_item_id",
        "anchor_item_id",
        "target",
        "microcat_id",
        "region_id",
        "generator_rank",
    }
]
assert len(fields) == 16


def features(day):
    sql = ",".join(f"{c}::FLOAT AS {c}" for c in fields)
    data = db.execute(
        f"SELECT {sql},target::TINYINT AS target FROM '{file(day)}' ORDER BY request_id,generator_rank"
    ).fetchnumpy()
    x = np.empty((len(data["target"]), len(fields)), dtype=np.float32, order="F")
    for j, key in enumerate(fields):
        x[:, j] = np.ma.filled(data[key], np.nan)
    return x, data["target"]


def fit(end):
    width = 3
    days = range(end - width, end)
    n = sum(db.execute(f"SELECT count(*) FROM '{file(d)}'").fetchone()[0] for d in days)
    X = np.empty((n, len(fields)), dtype=np.float32, order="F")
    y = np.empty(n, dtype="int8")
    i = 0
    for d in days:
        a, b = features(d)
        X[i : i + len(b)] = a
        y[i : i + len(b)] = b
        print(d, len(b), b.sum(), flush=True)
        i += len(b)
        del a, b
    assert i == n
    model = CatBoostClassifier(
        iterations=90,
        depth=6,
        learning_rate=0.13,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=30,
    )
    model.fit(Pool(X, y, feature_names=fields, thread_count=4))
    model.save_model(f"work/fitted/i2i{end}.cbm")
    return model


def rank(d, model):
    # The rank passed to the funnel must be out of time for this cutoff.
    x = db.execute(f"""select request_id q,candidate_item_id item_id,generator_rank r,{",".join(fields)}
        from 'work/history/train_day{d}.parquet' t semi join 'work/shared/rq{d}.parquet' a
        on t.request_id=a.q""").df()
    y = x[["q", "item_id", "r"]].copy()
    y["score"] = model.predict(
        x[fields].astype("float32"), prediction_type="RawFormulaVal", thread_count=4
    )
    db.register("rank_data", y)
    db.execute(f"""copy (select q,item_id,row_number() over(partition by q order by score desc,r) pos from rank_data)
    to 'work/retrieval/a{d}.parquet'""")
    db.unregister("rank_data")


if __name__ == "__main__":
    d = int(sys.argv[1])
    model = fit(d)
    if d < 29:
        rank(d, model)
