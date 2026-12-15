"""Build a historical snapshot in four independent in-memory DuckDB sessions."""

import sys

import duckdb


def connect():
    db = duckdb.connect()
    db.execute("SET threads=4; SET memory_limit='3GB'; SET temp_directory='work/tmp_history'")
    return db


def label_requests(d):
    db = connect()

    def run(sql):
        return db.execute(sql).fetchall()

    day = 86400 * 1000000
    days_back = 29 - d
    cut = -days_back * day
    run(f"""CREATE VIEW past AS SELECT * FROM 'data/history.parquet'
    WHERE event_time_offset_us < {cut}""")
    run(f"""CREATE VIEW future AS SELECT DISTINCT user_id,item_id FROM 'data/history.parquet'
    WHERE event_time_offset_us >= {cut} AND event_time_offset_us < {cut + day}
    AND event_type='first_text_message'""")
    # Восстанавливаем каталог по прошлым событиям. Учитываем только объявления, известные до отсечения. Последние известные категория и регион определяют группу.
    run(f"""CREATE TEMP TABLE pool AS
    SELECT item_id,arg_max(microcat_id,event_time_offset_us) microcat_id,
    arg_max(location_id,event_time_offset_us) location_id,arg_max(region_id,event_time_offset_us) region_id,
    countif(event_type='first_text_message' AND event_time_offset_us>={cut - day}) msgs,
    countif(event_type='view' AND event_time_offset_us>={cut - day}) views
    FROM past GROUP BY item_id""")
    run(f"""CREATE TEMP TABLE anchors AS
    SELECT DISTINCT user_id,item_id AS anchor,microcat_id,region_id
    FROM past JOIN pool USING(item_id,microcat_id,region_id)
    WHERE event_type='view' AND event_time_offset_us>={cut - day // 4}""")
    print(
        "Товаров, запросов до отбора:",
        run("SELECT (SELECT count(*) FROM pool),count(*) FROM anchors"),
    )
    # Составляем ключ ответов. Один запрос — одна пара покупатель и опорное объявление. Для NDCG оставляем запросы с хотя бы одним доступным ответом. Будущее используется только для оценки и отбора оцениваемых запросов.
    run("""CREATE TEMP TABLE truth AS
    WITH targets AS (
     SELECT user_id,item_id,microcat_id,region_id FROM future JOIN pool USING(item_id)
     ANTI JOIN (SELECT user_id,item_id FROM past WHERE event_type='first_text_message') USING(user_id,item_id)
    )
    SELECT user_id,anchor,item_id FROM anchors JOIN targets USING(user_id,microcat_id,region_id)
    WHERE anchor<>item_id""")
    run("""CREATE TEMP TABLE req AS SELECT row_number() OVER(ORDER BY user_id,anchor) AS q,*
    FROM anchors SEMI JOIN truth USING(user_id,anchor)""")
    run(
        """CREATE TEMP TABLE labels AS SELECT q,item_id FROM req JOIN truth USING(user_id,anchor)"""
    )
    print(
        "Запросов, пользователей, ответов:",
        run("SELECT count(*),count(distinct user_id),(SELECT count(*) FROM labels) FROM req"),
    )
    # Готовим источники кандидатов только из прошлого. В каждой группе сортируем по сообщениям за сутки, затем по просмотрам. Берём запас на исключения.
    run("""CREATE TEMP TABLE popular AS
    SELECT item_id,microcat_id,region_id,row_number() OVER
    (PARTITION BY microcat_id,region_id ORDER BY msgs DESC,views DESC,item_id) pos
    FROM pool SEMI JOIN req USING(microcat_id,region_id) QUALIFY pos<=150""")
    run("""CREATE TEMP TABLE personal AS
    SELECT user_id,item_id,bool_or(event_type='first_text_message') contacted,
    bool_or(event_type='favorite') fav,max(event_time_offset_us) last_seen,
    min(event_time_offset_us) FILTER(event_type='view') first_view,
    max(event_time_offset_us) FILTER(event_type='view') last_view,
    countif(event_type='view') nviews
    FROM past SEMI JOIN req USING(user_id) GROUP BY user_id,item_id""")
    run("""CREATE TEMP TABLE candidates AS
    WITH pairs AS (
     SELECT q,item_id FROM req JOIN popular USING(microcat_id,region_id)
     UNION
     SELECT q,item_id FROM req JOIN personal USING(user_id)
     JOIN pool USING(item_id,microcat_id,region_id)
    )
    SELECT q,item_id,pos,fav,last_seen,nviews
    FROM pairs JOIN req USING(q) LEFT JOIN personal USING(user_id,item_id)
    LEFT JOIN popular USING(item_id,microcat_id,region_id)
    WHERE item_id<>anchor AND NOT coalesce(contacted,false)""")
    assert not run("SELECT q,item_id FROM candidates GROUP BY ALL HAVING count(*)>1 LIMIT 1")

    run(f"COPY pool TO 'work/history/d{d}_catalog.parquet' (FORMAT PARQUET)")

    for table in ["req", "labels", "personal", "candidates"]:
        run(f"COPY {table} TO 'work/history/d{d}_{table}.parquet' (FORMAT PARQUET)")
    run(f"""COPY (SELECT user_id,item_id,max(event_time_offset_us) FILTER(event_type='view') tv,
    min(event_time_offset_us) FILTER(event_type='view') first_v,
    min(event_time_offset_us) FILTER(event_type='first_text_message') tm
    FROM past WHERE event_type IN ('view','first_text_message')
    GROUP BY user_id,item_id) TO 'work/history/d{d}_user.parquet' (FORMAT PARQUET)""")
    run(f"""COPY (SELECT item_id,microcat_id,region_id FROM pool SEMI JOIN req USING(microcat_id,region_id))
     TO 'work/history/d{d}_pool.parquet' (FORMAT PARQUET)""")

    db.close()


def co_views(d):
    db = connect()

    def run(sql):
        return db.execute(sql).fetchall()

    for table in ["req", "labels", "personal", "candidates", "pool"]:
        run(f"CREATE VIEW {table} AS FROM 'work/history/d{d}_{table}.parquet'")
    run(f"""CREATE TEMP TABLE a AS SELECT user_id,item_id AS anchor,microcat_id,region_id,tv,first_v
    FROM 'work/history/d{d}_user.parquet' JOIN (SELECT DISTINCT anchor AS item_id,microcat_id,region_id FROM req) USING(item_id)
    WHERE tv IS NOT NULL""")
    print("Опорные просмотры после объединения повторов", run("select count(*) from a"))
    # Каждая строка таблицы действий соответствует одному покупателю и товару. Сравниваем только пары в одной микрокатегории и регионе. Вес по времени уменьшается вдвое за час между последними просмотрами.
    run(f"""COPY (
    WITH b AS (
     SELECT user_id,item_id,microcat_id,region_id,tv,tm FROM 'work/history/d{d}_user.parquet'
     JOIN pool USING(item_id) SEMI JOIN a USING(user_id)
    )
    SELECT anchor,item_id,count(b.tv) AS co,
     sum(pow(2.0,-abs(a.tv-b.tv)/3600000000.0)) AS decay,
     countif(b.tm>a.first_v) AS msg
    FROM a JOIN b USING(user_id,microcat_id,region_id)
    WHERE anchor<>item_id
    GROUP BY anchor,item_id
    ) TO 'work/history/d{d}_edges.parquet' (FORMAT PARQUET)""")
    print("Пар объявлений", run(f"SELECT count(*) FROM 'work/history/d{d}_edges.parquet'"))
    # Для косинуса считаем аудиторию каждого товара по всей прошлой истории, включая покупателей, которые не открывали опорные объявления из проверки.
    run(f"""COPY (
    WITH counts AS (SELECT item_id,count(*) viewers FROM 'work/history/d{d}_user.parquet'
     WHERE tv IS NOT NULL GROUP BY item_id)
    SELECT e.*,co/sqrt(x.viewers*y.viewers) AS cosine
    FROM 'work/history/d{d}_edges.parquet' e JOIN counts x ON anchor=x.item_id
    LEFT JOIN counts y ON e.item_id=y.item_id
    ) TO 'work/history/d{d}_i2i.parquet' (FORMAT PARQUET)""")

    db.close()


def shortlist(d):
    db = connect()

    def run(sql):
        return db.execute(sql).fetchall()

    for t in ["req", "labels", "personal", "candidates", "i2i"]:
        run(f"CREATE VIEW {t} AS FROM 'work/history/d{d}_{t}.parquet'")
    run("""CREATE TEMP TABLE base AS SELECT q,item_id,row_number() OVER
    (PARTITION BY q ORDER BY fav DESC NULLS LAST,last_seen DESC NULLS LAST,pos,item_id) br
    FROM candidates QUALIFY br<=100""")

    # Для каждого опорного товара сначала берём 150 соседей с положительным сигналом. Убираем прошлые контакты и оставляем до 100. Равенство решаем по item_id.
    def neighbors(metric):
        run(f"""CREATE OR REPLACE TEMP TABLE extra AS
        WITH near AS (
          SELECT anchor,item_id,{metric} AS val FROM i2i WHERE {metric}>0
          QUALIFY row_number() OVER(PARTITION BY anchor ORDER BY {metric} DESC,item_id)<=150
        )
        SELECT q,item_id,row_number() OVER(PARTITION BY q ORDER BY val DESC,item_id) er
        FROM near JOIN req USING(anchor)
        ANTI JOIN (SELECT user_id,item_id FROM personal WHERE contacted) USING(user_id,item_id)
        QUALIFY er<=100""")

    neighbors("decay")
    run("""CREATE TEMP TABLE top_list AS WITH b AS (
     SELECT q,item_id,br,last_seen FROM base JOIN candidates USING(q,item_id)
    )
    SELECT q,item_id,row_number() OVER(PARTITION BY q ORDER BY
     CASE WHEN last_seen IS NOT NULL THEN br END NULLS LAST, er NULLS LAST,br,item_id) r
    FROM b FULL JOIN extra USING(q,item_id) QUALIFY r<=100""")

    run(f"COPY top_list TO 'work/history/d{d}_top.parquet' (FORMAT PARQUET)")
    print("Кандидатов", run("SELECT count(*) FROM top_list"))

    db.close()


def training_pairs(d):
    db = connect()

    def run(sql):
        return db.execute(sql).fetchall()

    for t in ["req", "labels", "personal", "catalog", "top", "i2i"]:
        run(f"CREATE VIEW {t} AS FROM 'work/history/d{d}_{t}.parquet'")
    cut = (d - 29) * 86400000000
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
    ) TO 'work/history/train_day{d}.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)""")
    # Контроль. Не добавляем пропущенные релевантные товары. Сохраняем группы без попаданий для оценки генератора.
    run(f"CREATE VIEW train AS FROM 'work/history/train_day{d}.parquet'")
    n = run("SELECT count(*) FROM top")[0][0]
    assert run("SELECT count(*) FROM train")[0][0] == n
    assert not run(
        """SELECT request_id FROM train GROUP BY 1 HAVING count(*)>100 OR count(*)<>count(distinct candidate_item_id) LIMIT 1"""
    )
    assert not run("""SELECT 1 FROM train WHERE anchor_recency_min NOT BETWEEN 0 AND 360 OR user_anchor_views<1 OR candidate_recency_min<0 OR
    (candidate_viewed_before_anchor+candidate_viewed_after_anchor)>user_candidate_views LIMIT 1""")
    print(run("SELECT count(*),sum(target),avg(target),count(distinct request_id) FROM train"))
    print(
        run(
            "SELECT countif(y=0),min(n),max(n) FROM (SELECT request_id,sum(target)y,count(*)n FROM train GROUP BY 1)"
        )
    )
    print(
        run(
            "SELECT candidate_viewed_before_anchor,candidate_viewed_after_anchor,count(*),sum(target) FROM train GROUP BY ALL ORDER BY 1,2"
        )
    )

    db.close()


if __name__ == "__main__":
    d = int(sys.argv[1])
    assert 21 <= d <= 28
    label_requests(d)
    co_views(d)
    shortlist(d)
    training_pairs(d)
