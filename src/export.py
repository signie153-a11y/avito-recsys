"""Validate all lists and export the same predictions for both test sets."""

import hashlib
from pathlib import Path

import duckdb

C = Path("work/scored")
PARTS = 24
assert {p.name for p in C.glob("result_*.parquet")} == {f"result_{i}.parquet" for i in range(PARTS)}
db = duckdb.connect("work/full.duckdb", read_only=True)
run = db.execute
run("set threads=4;set memory_limit='4GB'")
run(f"create temp table picks as from '{C}/result_*.parquet'")
assert not run("select 1 from picks anti join req using(q) limit 1").fetchone()
assert not run("""select q from picks group by q having count(*)>10 or count(*)<>count(distinct item_id)
 or min(place)<>1 or max(place)<>count(*) or count(distinct place)<>count(*) limit 1""").fetchone()
assert not run("""select 1 from picks join req using(q) left join 'data/catalog.parquet' c using(item_id)
 left join (select user_id,item_id from 'data/history.parquet' where event_type='first_text_message') h
 on h.user_id=req.user_id and h.item_id=picks.item_id
 where c.item_id is null or c.microcat_id is distinct from req.microcat_id or c.region_id is distinct from req.region_id
 or picks.item_id=req.anchor or h.item_id is not null limit 1""").fetchone()
run("""create temp table answers as select q,request_id,count(item_id) n,string_agg(item_id::varchar,' ' order by place) item_ids
 from req left join picks using(q) group by q,request_id""")
# Short lists are legal only when all eligible items are exhausted.
short = run("""with small as (select req.*,n from req join answers using(q,request_id) where n<10)
 select q,n,count(*) legal from small join pool using(microcat_id,region_id)
 anti join (from pers where tm is not null) using(user_id,item_id) where anchor<>item_id
 group by q,n having count(*)>n""").fetchall()
assert not short, short[:10]
for suffix in ["", "_extra"]:
    src = f"'data/requests{suffix}.parquet'"
    file = Path("output") / f"answer{suffix}.csv"
    assert not run(f"""select 1 from {src} a left join req b using(request_id) where b.q is null or
     a.user_id<>b.user_id or a.anchor_item_id<>b.anchor or a.anchor_view_offset_us<>b.atime limit 1""").fetchone()
    n = run(f"select count(distinct request_id) from {src}").fetchone()[0]
    run(
        f"copy (select request_id,item_ids from answers join {src} using(request_id) order by request_id) to '{file}' (format csv,header)"
    )
    with file.open(encoding="utf8") as f:
        assert f.readline().strip() == "request_id,item_ids"
        assert sum(1 for line in f) == n
    if not suffix:
        assert file.stat().st_size < 5000000
    print(file, n, file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())
    print(
        run(
            f"select n,count(*) from answers join {src} using(request_id) group by n order by n"
        ).fetchall()
    )
db.close()
