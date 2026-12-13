# %% Время. Меняя days_back, можно повторить проверку на другом дне.
import duckdb
db=duckdb.connect()
db.execute("SET threads=4; SET memory_limit='3GB'; SET temp_directory='.tmp'")
def run(sql):
    return db.execute(sql).fetchall()
day=86400*1000000
days_back=4
cut=-days_back*day
run(f"""CREATE VIEW past AS SELECT * FROM 'data/history.parquet'
WHERE event_time_offset_us < {cut}""")
run(f"""CREATE VIEW future AS SELECT DISTINCT user_id,item_id FROM 'data/history.parquet'
WHERE event_time_offset_us >= {cut} AND event_time_offset_us < {cut+day}
AND event_type='first_text_message'""")
# %% Восстанавливаем каталог по прошлым событиям. Учитываем только объявления, известные до отсечения. Последние известные категория и регион определяют группу.
run(f"""CREATE TEMP TABLE pool AS
SELECT item_id,arg_max(microcat_id,event_time_offset_us) microcat_id,
arg_max(location_id,event_time_offset_us) location_id,arg_max(region_id,event_time_offset_us) region_id,
countif(event_type='first_text_message' AND event_time_offset_us>={cut-day}) msgs,
countif(event_type='view' AND event_time_offset_us>={cut-day}) views
FROM past GROUP BY item_id""")
run(f"""CREATE TEMP TABLE anchors AS
SELECT DISTINCT user_id,item_id AS anchor,microcat_id,region_id
FROM past JOIN pool USING(item_id,microcat_id,region_id)
WHERE event_type='view' AND event_time_offset_us>={cut-day//4}""")
print('Товаров, запросов до отбора:',run('SELECT (SELECT count(*) FROM pool),count(*) FROM anchors'))
# %% Составляем ключ ответов. Один запрос — одна пара покупатель и опорное объявление. Для NDCG оставляем запросы с хотя бы одним доступным ответом. Будущее используется только для оценки и отбора оцениваемых запросов.
run("""CREATE TEMP TABLE truth AS
WITH targets AS (
 SELECT user_id,item_id,microcat_id,region_id FROM future JOIN pool USING(item_id)
 ANTI JOIN (SELECT user_id,item_id FROM past WHERE event_type='first_text_message') USING(user_id,item_id)
)
SELECT user_id,anchor,item_id FROM anchors JOIN targets USING(user_id,microcat_id,region_id)
WHERE anchor<>item_id""")
run("""CREATE TEMP TABLE req AS SELECT row_number() OVER(ORDER BY user_id,anchor) AS q,*
FROM anchors SEMI JOIN truth USING(user_id,anchor)""")
run("""CREATE TEMP TABLE labels AS SELECT q,item_id FROM req JOIN truth USING(user_id,anchor)""")
print('Запросов, пользователей, ответов:',run('SELECT count(*),count(distinct user_id),(SELECT count(*) FROM labels) FROM req'))
# %% Готовим источники кандидатов только из прошлого. В каждой группе сортируем по сообщениям за сутки, затем по просмотрам. Берём запас на исключения.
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

run("COPY pool TO 'data/d25_catalog.parquet' (FORMAT PARQUET)")

for table in ['req','labels','personal','candidates']:
    run(f"COPY {table} TO 'data/d25_{table}.parquet' (FORMAT PARQUET)")
run("""COPY (SELECT user_id,item_id,max(event_time_offset_us) FILTER(event_type='view') tv,
min(event_time_offset_us) FILTER(event_type='view') first_v,
min(event_time_offset_us) FILTER(event_type='first_text_message') tm
FROM past WHERE event_type IN ('view','first_text_message')
GROUP BY user_id,item_id) TO 'data/d25_user.parquet' (FORMAT PARQUET)""")
run("""COPY (SELECT item_id,microcat_id,region_id FROM pool SEMI JOIN req USING(microcat_id,region_id))
 TO 'data/d25_pool.parquet' (FORMAT PARQUET)""")

db.close()
# %% Собираем историю покупателей для нужных групп. Кэш создаётся выше.
import duckdb
db=duckdb.connect()
db.execute("SET threads=4; SET memory_limit='3GB'; SET temp_directory='.tmp'")
def run(sql):
    return db.execute(sql).fetchall()
for table in ['req','labels','personal','candidates','pool']:
    run(f"CREATE VIEW {table} AS FROM 'data/d25_{table}.parquet'")
run("""CREATE TEMP TABLE a AS SELECT user_id,item_id AS anchor,microcat_id,region_id,tv,first_v
FROM 'data/d25_user.parquet' JOIN (SELECT DISTINCT anchor AS item_id,microcat_id,region_id FROM req) USING(item_id)
WHERE tv IS NOT NULL""")
print('Опорные просмотры после объединения повторов',run('select count(*) from a'))
# %% Каждая строка v_user соответствует одному покупателю и товару. Сравниваем только пары в одной микрокатегории и регионе. Вес по времени уменьшается вдвое за час между последними просмотрами.
run("""COPY (
WITH b AS (
 SELECT user_id,item_id,microcat_id,region_id,tv,tm FROM 'data/d25_user.parquet'
 JOIN pool USING(item_id) SEMI JOIN a USING(user_id)
)
SELECT anchor,item_id,count(b.tv) AS co,
 sum(pow(2.0,-abs(a.tv-b.tv)/3600000000.0)) AS decay,
 countif(b.tm>a.first_v) AS msg
FROM a JOIN b USING(user_id,microcat_id,region_id)
WHERE anchor<>item_id
GROUP BY anchor,item_id
) TO 'data/d25_edges.parquet' (FORMAT PARQUET)""")
print('Пар объявлений',run("SELECT count(*) FROM 'data/d25_edges.parquet'"))
# %% Для косинуса считаем аудиторию каждого товара по всей прошлой истории, включая покупателей, которые не открывали опорные объявления из проверки.
run("""COPY (
WITH counts AS (SELECT item_id,count(*) viewers FROM 'data/d25_user.parquet'
 WHERE tv IS NOT NULL GROUP BY item_id)
SELECT e.*,co/sqrt(x.viewers*y.viewers) AS cosine
FROM 'data/d25_edges.parquet' e JOIN counts x ON anchor=x.item_id
LEFT JOIN counts y ON e.item_id=y.item_id
) TO 'data/d25_i2i.parquet' (FORMAT PARQUET)""")

db.close()
# %% Та же проверка, что в validation.py. Все запросы участвуют в среднем, даже если кандидатов нет.
import duckdb,csv
db=duckdb.connect()
db.execute("SET threads=4; SET memory_limit='3GB'; SET temp_directory='.tmp'")
def run(sql):
    return db.execute(sql).fetchall()
for t in ['req','labels','personal','candidates','i2i']:
    run(f"CREATE VIEW {t} AS FROM 'data/d25_{t}.parquet'")
run("""CREATE TEMP TABLE base AS SELECT q,item_id,row_number() OVER
(PARTITION BY q ORDER BY fav DESC NULLS LAST,last_seen DESC NULLS LAST,pos,item_id) br
FROM candidates QUALIFY br<=100""")
# %% Для каждого опорного товара сначала берём 150 соседей с положительным сигналом. Убираем прошлые контакты и оставляем до 100. Равенство решаем по item_id.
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

neighbors('decay')
run("""CREATE TEMP TABLE top_list AS WITH b AS (
 SELECT q,item_id,br,last_seen FROM base JOIN candidates USING(q,item_id)
)
SELECT q,item_id,row_number() OVER(PARTITION BY q ORDER BY
 CASE WHEN last_seen IS NOT NULL THEN br END NULLS LAST, er NULLS LAST,br,item_id) r
FROM b FULL JOIN extra USING(q,item_id) QUALIFY r<=100""")

run("COPY top_list TO 'data/d25_top.parquet' (FORMAT PARQUET)")
print('Кандидатов',run('SELECT count(*) FROM top_list'))
db.close()

