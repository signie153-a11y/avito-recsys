"""Retrieve by similar buyers and implicit-feedback matrix factorization."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

C = Path("work/retrieval")
DAY = 86400000000


def generate(d, mode):
    t = time.time()
    cut = (d - 29) * DAY
    db = duckdb.connect("work/full.duckdb", read_only=True) if d == 29 else duckdb.connect()
    run = db.execute
    run(
        "SET threads=4;SET memory_limit='4GB';SET preserve_insertion_order=false;SET temp_directory='work/retrieval/tmp_s'"
    )

    def table(name, query):
        run(f"create or replace temp table {name} as " + query)
        print(
            d,
            name,
            run("select count(*) from " + name).fetchone()[0],
            round(time.time() - t),
            flush=True,
        )

    for name in ["pp", "items", "rq"]:
        run(f"create temp view {name} as from 'work/shared/{name}{d}.parquet'")
    source = "ui" if d == 29 else f"'work/history/d{d}_user.parquet'"
    table(
        "acts",
        f"""select user_id,item_id,microcat_id,region_id,tv,tm,
      count(*) over(partition by user_id,microcat_id,region_id) n
      from {source} join items using(item_id)
      where tv>={cut - 7 * DAY} or tm>={cut - 7 * DAY}""",
    )
    if mode != "als":
        table(
            "seeds",
            f"""select q,item_id,case when contacted then 2.5 when fav>0 then 1.8 else 1 end*pow(2,(last_seen - {cut})/{2 * DAY}.0) w
          from pp where last_seen>={cut - 7 * DAY}
          qualify row_number() over(partition by q order by w desc,last_seen desc,item_id)<=20""",
        )
        parts = 16 if d == 29 else 1
        for i in range(parts):
            table("part", f"from rq where hash(q)%{parts}={i}")
            table(
                "peers",
                f"""with overlap as (
              select s.q,a.user_id, sum(s.w*if(tm is null,1,1.8)*pow(2,(greatest(tv,tm) - {cut})/{3 * DAY}.0)/sqrt(5+i.v7)) sim,max(n) n
              from part r join seeds s using(q) join acts a using(item_id) join items i using(item_id)
              where a.user_id<>r.user_id and n between 2 and 350 group by s.q,a.user_id)
              select q,user_id,sim/sqrt(n+10) affinity from overlap
              qualify row_number() over(partition by q order by affinity desc,user_id)<=50""",
            )
            table(
                "neigh",
                f"""select p.q,a.item_id,
              sum(affinity*if(tm is not null,4,1)*pow(2,(greatest(tv,tm) - {cut})/{2 * DAY}.0)) strength,
              count(*) votes,count(tm) messages
              from peers p join part r using(q) join acts a on a.user_id=p.user_id and a.microcat_id=r.microcat_id and a.region_id=r.region_id
              anti join pp on pp.q=p.q and pp.item_id=a.item_id
              group by p.q,a.item_id qualify row_number() over(partition by p.q order by strength desc,a.item_id)<=100""",
            )
            run(f"copy neigh to 'work/retrieval/n{d}_{i}.parquet'")
    # Fit only on past interactions. The group index and row order fix ALS inputs.
    if mode != "peer":
        table(
            "groups_als",
            """select microcat_id,region_id,row_number() over(order by microcat_id,region_id)::int gid
          from items where v7>=3 group by microcat_id,region_id having count(*)>=300""",
        )
        table(
            "ratings",
            f"""select gid,user_id,item_id,
         (1+if(tm is null,8,32)*pow(2,(greatest(tv,tm) - {cut})/{4 * DAY}.0))::float confidence
         from acts join groups_als using(microcat_id,region_id) join items using(item_id,microcat_id,region_id)
         where v7>=3 and n<=350""",
        )
        reqs = run("select gid,q,user_id from rq join groups_als using(microcat_id,region_id)").df()
        ids = set(reqs.gid)
        run("create temp table als(q bigint,item_id bigint,als_score float)")
        with threadpool_limits(limits=1, user_api="blas"):
            for chunk in range(12):
                data = run(f"from ratings where gid%12={chunk} order by gid,user_id,item_id").df()
                result = []
                for gid, x in data.groupby("gid", sort=False):
                    if gid not in ids:
                        continue
                    rows, users = pd.factorize(x.user_id)
                    cols, items = pd.factorize(x.item_id)
                    mat = csr_matrix(
                        (x.confidence.to_numpy(), (rows, cols)), shape=(len(users), len(items))
                    )
                    sub = reqs.loc[reqs.gid == gid]
                    idx = users.get_indexer(sub.user_id)
                    qids = sub.q.to_numpy()[idx >= 0]
                    idx = idx[idx >= 0].astype("int32")
                    if not len(idx):
                        continue
                    model = AlternatingLeastSquares(
                        factors=24,
                        regularization=0.15,
                        iterations=6,
                        num_threads=3,
                        random_state=42,
                    )
                    model.fit(mat, show_progress=False)
                    # Score in blocks and oversample before filtering seen items.
                    for j in range(0, len(idx), 256):
                        ix = idx[j : j + 256]
                        scores = model.user_factors[ix] @ model.item_factors.T
                        scores[mat[ix].nonzero()] = -np.inf
                        top = np.argpartition(scores, -140, axis=1)[:, -140:]
                        result.append(
                            pd.DataFrame(
                                {
                                    "q": np.repeat(qids[j : j + 256], 140),
                                    "item_id": items.to_numpy()[top.ravel()],
                                    "als_score": np.take_along_axis(scores, top, axis=1).ravel(),
                                }
                            )
                        )
                if result:
                    frame = pd.concat(result, ignore_index=True)
                    db.register("out_als", frame)
                    run("""insert into als select * from out_als anti join pp using(q,item_id)
                         where als_score>0 qualify row_number() over(partition by q order by als_score desc,item_id)<=100""")
                    db.unregister("out_als")
                print(d, "ALS", chunk, round(time.time() - t))
        print(run("select count(*),count(distinct q) from als").fetchall())
        run(f"copy als to 'work/retrieval/l{d}.parquet'")
    db.close()


if __name__ == "__main__":
    for d in sys.argv[2:]:
        generate(int(d), sys.argv[1])
