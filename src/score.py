"""Prepare and score bounded-size partitions for the extended request set."""

import gc
import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from features import connect, features, init, sources

PARTS = 24


def predict(start):
    db = connect()
    init(db, 29)
    model = CatBoostClassifier().load_model("models/interest.cbm")
    contact = CatBoostClassifier().load_model("models/contact.cbm")
    assert model.feature_names_ == contact.feature_names_
    for i in range(start, PARTS):
        t = time.time()
        sources(db, 29, i)
        tmp = Path("work/scored") / "live.parquet"
        features(db, 29, tmp)
        x = db.execute(f"""select q,item_id,{",".join(model.feature_names_)} from '{tmp}'""").df()
        pred = x[["q", "item_id"]].copy()
        # Message implies engagement, so P(M) = P(A) * P(M | A).
        pred["score"] = (
            model.predict_proba(x[model.feature_names_], thread_count=4)[:, 1]
            * contact.predict_proba(x[model.feature_names_], thread_count=4)[:, 1]
        )
        assert np.isfinite(pred.score).all()
        db.register("scored", pred)
        db.execute(f"""copy (select q,item_id,row_number() over(partition by q order by score desc,item_id) place
           from scored qualify place<=10) to 'work/scored/result_{i}.parquet'""")
        db.unregister("scored")
        print("scored", i, len(x), round(time.time() - t, 1))
        del x, pred
        gc.collect()
    db.close()


if __name__ == "__main__":
    predict(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
