import duckdb
from pathlib import Path
db=duckdb.connect('data/full.duckdb',read_only=True)
run=db.execute
run("SET threads=4; SET memory_limit='4GB'")
assert all(Path(f'data/out_{i}.parquet').is_file() for i in range(10))
run("CREATE TEMP TABLE picks AS FROM 'data/out_[0-9].parquet'")
assert not run("""SELECT q FROM picks GROUP BY q HAVING count(*)>10 OR count(*)<>count(distinct item_id)
 OR count(distinct place)<>count(*) OR min(place)<>1 OR max(place)<>count(*) LIMIT 1""").fetchone()
assert not run("""SELECT 1 FROM picks JOIN req USING(q) LEFT JOIN 'data/catalog.parquet' c USING(item_id)
LEFT JOIN (SELECT user_id,item_id FROM 'data/history.parquet' WHERE event_type='first_text_message') h
ON req.user_id=h.user_id AND picks.item_id=h.item_id
WHERE c.item_id IS NULL OR c.microcat_id<>req.microcat_id OR c.region_id<>req.region_id OR
anchor=picks.item_id OR h.user_id IS NOT NULL LIMIT 1""").fetchone()
run("""CREATE TEMP TABLE result AS
SELECT request_id,string_agg(item_id::varchar,' ' ORDER BY place) item_ids FROM req LEFT JOIN picks USING(q) GROUP BY request_id""")
for suffix in ['','_extra']:
    file=Path(f'answer{suffix}.csv')
    source=f"read_parquet('data/requests{suffix}.parquet')"
    assert not run(f"""SELECT 1 FROM {source} a LEFT JOIN req b USING(request_id)
    WHERE b.q IS NULL OR a.user_id<>b.user_id OR anchor_item_id<>anchor OR anchor_view_offset_us<>atime LIMIT 1""").fetchone()
    run(f"""COPY (SELECT request_id,item_ids FROM {source} JOIN result USING(request_id)
    ORDER BY request_id) TO '{file}' (HEADER,FORMAT CSV)""")
    n=run(f'SELECT count(*) FROM {source}').fetchone()[0]
    with file.open(encoding='utf-8') as f:
        assert f.readline().strip()=='request_id,item_ids'
        assert sum(1 for line in f)==n
    print(file,n,file.stat().st_size,run(f"""SELECT len(string_split(item_ids,' ')),count(*) FROM {source}
       JOIN result USING(request_id) GROUP BY 1 ORDER BY 1""").fetchall())
    if not suffix: assert file.stat().st_size<5000000
