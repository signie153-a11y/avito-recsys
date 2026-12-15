"""Build the untruncated candidate union and its pre-cutoff features."""

import sys
from pathlib import Path

import duckdb

C = Path("work/retrieval")
DAY = 86400000000


def connect():
    db = duckdb.connect()
    db.execute(
        "SET threads=4;SET memory_limit='4GB';SET preserve_insertion_order=false;SET temp_directory='work/retrieval/tmp_features'"
    )
    return db


def init(db, d):
    run = db.execute
    for name in ["pp", "items", "rq"]:
        run(f"create view {name} as from 'work/shared/{name}{d}.parquet'")
    if d < 29:
        run(f"create view labels as from 'work/shared/y{d}.parquet'")
    else:
        run("create view labels as select q,anchor item_id from rq where false")
    run("""create table personal as select q,item_id,location_id,nv,fav,tv,first_v,last_seen,contacted,
      row_number() over(partition by q order by last_seen desc,item_id) personal_order,
      count(*) over(partition by q) cnt,
      countif(contacted) over(partition by q) contacted_count,
      sum(nv) over(partition by q,location_id) loc_views,
      countif(contacted) over(partition by q,location_id) loc_contacts,
      sum(fav) over(partition by q) fav_count,
      sum(nv) over(partition by q) views_total,
      max(last_seen) over(partition by q,location_id) loc_last
      from pp""")
    run(
        "create table loc as select distinct q,location_id,loc_views,loc_contacts,loc_last from personal"
    )
    run(
        """create table info as select item_id,microcat_id,region_id,location_id,v1,m3,views,msgs,f24,f7,v7,m7,age_min from items"""
    )


def sources(db, d, i=0):
    """Use one row per query and candidate. A missing source rank stays NULL."""
    run = db.execute
    for key in ("a", "n", "l"):
        if d == 29:
            pattern = f"{C}/part_{key}/batch={i}/*.parquet"
        else:
            suffix = "_*" if key == "n" else ""
            pattern = f"{C}/{key}{d}{suffix}.parquet"
        run(f"create or replace temp view src_{key} as from '{pattern}'")
    run("""create or replace temp table candidates as with
        peers as (select *,row_number() over(partition by q order by strength desc,item_id) nr,
        strength/max(strength) over(partition by q) rel from src_n),
        latent as (select *,row_number() over(partition by q order by als_score desc,item_id) ar from src_l)
        select q,item_id,a.pos p1,nr,strength,votes,messages,rel,ar,als_score
        from src_a a
        full join peers using(q,item_id) full join latent using(q,item_id)""")
    if d < 29:
        assert not run(
            "select q from candidates group by q having count(*)<>count(distinct item_id) limit 1"
        ).fetchone()
        assert not run("""select 1 from candidates join rq using(q) left join pp using(q,item_id)
        where anchor=item_id or contacted limit 1""").fetchone()


# Smaller weighted positions win. The fixed tie-break also applies in backtests.
TOP100 = """qualify row_number() over(partition by q order by
 least(coalesce(p1*1.6,10000), coalesce(nr*2,10000), coalesce(ar*4,10000)),
 p1,nr,ar,item_id)<=100"""


def features(db, d, out):
    filter_sql = TOP100
    db.execute(f"""copy (with picked as (select * from candidates {filter_sql}),
      raw as (select t.*,
      a.location_id=i.location_id same_loc,a.cnt,a.contacted_count,a.views_total,a.fav_count,
      a.nv av,a.fav af,({(d - 29) * DAY}-atime)/6e7 age,
      coalesce(p.nv,0) nv, coalesce(p.fav,0) fav,p.personal_order,(atime-p.tv)/6e7 delay,(p.tv-p.first_v)/6e7 span_min,
      coalesce(l.loc_views,0)/a.views_total loc_ratio,coalesce(l.loc_contacts,0) loc_contacts,(atime-l.loc_last)/6e7 loc_delay,
      i.v1,i.m3,i.views,i.msgs,i.f24,i.f7,i.v7,i.m7,i.age_min,
      t.strength/sqrt(3+i.v7) adj,(i.m7+0.4)/(20+i.v7) conv,(i.msgs+0.4)/(20+i.views) conv24
      from picked t join rq using(q) join personal a on t.q=a.q and a.item_id=rq.anchor
      join info i on t.item_id=i.item_id and i.microcat_id=rq.microcat_id and i.region_id=rq.region_id
      left join loc l on t.q=l.q and i.location_id=l.location_id
      left join personal p on t.q=p.q and t.item_id=p.item_id
      where t.item_id<>rq.anchor and not coalesce(p.contacted,false))
      select q,item_id,(y.item_id is not null)::tinyint target,columns(c.* exclude(q,item_id))::float
      from raw c left join labels y using(q,item_id)) to '{out}'""")


def prepare(d):
    db = connect()
    init(db, d)
    sources(db, d)
    features(db, d, C / f"x{d}.parquet")
    print(
        d,
        db.execute(
            f"select count(*),sum(target),count(distinct q) from '{C}/x{d}.parquet'"
        ).fetchone(),
    )
    db.close()


if __name__ == "__main__":
    for day in sys.argv[1:]:
        prepare(int(day))
