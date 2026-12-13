# %% Признаки. Для запроса берём последнюю отметку просмотра опорного товара. Один и тот же покупатель может видеть кандидата по обе стороны от этой отметки.
import duckdb
db=duckdb.connect()
db.execute("SET threads=4; SET memory_limit='3GB'; SET temp_directory='.tmp'")
def run(sql):
    return db.execute(sql).fetchall()
for t in ['req','labels','personal','catalog','top','i2i']:
    run(f"CREATE VIEW {t} AS FROM 'data/d25_{t}.parquet'")
cut=-4*86400000000
assert not run(f"SELECT 1 FROM personal WHERE last_seen>={cut} LIMIT 1")
run(f"""COPY (
SELECT t.q AS request_id,r.user_id,r.anchor AS anchor_item_id,t.item_id AS candidate_item_id,
 t.r AS generator_rank,r.microcat_id,r.region_id,
 (a.location_id=b.location_id)::int same_location,
 p.nviews AS user_anchor_views,p.fav::int AS user_anchor_favorite,
 coalesce(c.nviews,0) AS user_candidate_views,coalesce(c.fav,false)::int AS user_candidate_favorite,
 coalesce(c.first_view<p.last_view,false)::int AS candidate_viewed_before_anchor,
 coalesce(c.last_view>p.last_view,false)::int AS candidate_viewed_after_anchor,
 ({cut}-p.last_view)/60000000.0 AS anchor_recency_min,
 ({cut}-c.last_view)/60000000.0 AS candidate_recency_min,
 (c.last_view-c.first_view)/60000000.0 AS candidate_span_min,
 b.views AS candidate_views_24h,b.msgs AS candidate_messages_24h,
 coalesce(e.co,0) co_views,coalesce(e.cosine,0) cosine_similarity,
 coalesce(e.decay,0) time_weighted_score,coalesce(e.msg,0) view_to_message_count,
 (l.item_id IS NOT NULL)::int AS target
FROM top t JOIN req r ON t.q=r.q
JOIN personal p ON p.user_id=r.user_id AND p.item_id=r.anchor
LEFT JOIN personal c ON c.user_id=r.user_id AND c.item_id=t.item_id
JOIN catalog a ON a.item_id=r.anchor
JOIN catalog b ON b.item_id=t.item_id AND b.microcat_id=r.microcat_id AND b.region_id=r.region_id
LEFT JOIN i2i e ON e.anchor=r.anchor AND e.item_id=t.item_id
LEFT JOIN labels l ON l.q=t.q AND l.item_id=t.item_id
WHERE NOT coalesce(c.contacted,false) AND t.item_id<>r.anchor
ORDER BY t.q,t.r
) TO 'data/train_day25.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)""")
# %% Контроль. Не добавляем пропущенные релевантные товары. Сохраняем группы без попаданий для оценки генератора.
run("CREATE VIEW train AS FROM 'data/train_day25.parquet'")
n=run('SELECT count(*) FROM top')[0][0]
assert run('SELECT count(*) FROM train')[0][0]==n
assert not run("""SELECT request_id FROM train GROUP BY 1 HAVING count(*)>100 OR count(*)<>count(distinct candidate_item_id) LIMIT 1""")
assert not run("""SELECT 1 FROM train WHERE anchor_recency_min NOT BETWEEN 0 AND 360 OR user_anchor_views<1 OR candidate_recency_min<0 OR
(candidate_viewed_before_anchor+candidate_viewed_after_anchor)>user_candidate_views LIMIT 1""")
print(run('SELECT count(*),sum(target),avg(target),count(distinct request_id) FROM train'))
print(run('SELECT countif(y=0),min(n),max(n) FROM (SELECT request_id,sum(target)y,count(*)n FROM train GROUP BY 1)'))
print(run('SELECT candidate_viewed_before_anchor,candidate_viewed_after_anchor,count(*),sum(target) FROM train GROUP BY ALL ORDER BY 1,2'))
print(run('SELECT request_id,anchor_item_id,candidate_item_id,user_anchor_views,user_anchor_favorite,user_candidate_views,user_candidate_favorite,candidate_viewed_before_anchor,candidate_viewed_after_anchor,target FROM train ORDER BY request_id,generator_rank LIMIT 5'))
run("COPY (FROM train WHERE request_id<=3 ORDER BY request_id,generator_rank) TO 'train_example.csv' (HEADER)")
db.close()
