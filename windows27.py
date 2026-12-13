"""Run after build_day.py for days 21 through 27. python windows27.py 1 3 6 eval"""
import sys,time,csv
from pathlib import Path
import numpy as np
import duckdb
from catboost import CatBoostClassifier,Pool
db=duckdb.connect()
db.execute("SET threads=3; SET memory_limit='2GB'; SET temp_directory='.tmp27'")
def file(d):
    return f"data/train_day{d}.parquet"
fields=[r[0] for r in db.execute(f"DESCRIBE FROM '{file(26)}'").fetchall() if r[0] not in {'request_id','user_id','candidate_item_id','anchor_item_id','target','microcat_id','region_id','generator_rank'}]
assert len(fields)==16
def features(day):
    sql=','.join(f'{c}::FLOAT AS {c}' for c in fields)
    data=db.execute(f"SELECT {sql},target::TINYINT AS target FROM '{file(day)}' ORDER BY request_id,generator_rank").fetchnumpy()
    x=np.empty((len(data['target']),len(fields)),dtype=np.float32,order='F')
    for j,key in enumerate(fields):
        x[:,j]=np.ma.filled(data[key],np.nan)
    return x,data['target']
def fit(width,end=27,output=None):
    days=range(end-width,end)
    n=sum(db.execute(f"SELECT count(*) FROM '{file(d)}'").fetchone()[0] for d in days)
    X=np.empty((n,len(fields)),dtype=np.float32,order='F')
    y=np.empty(n,dtype='int8')
    i=0
    for d in days:
        a,b=features(d)
        X[i:i+len(b)]=a
        y[i:i+len(b)]=b
        print(d,len(b),b.sum(),flush=True)
        i+=len(b)
        del a,b
    assert i==n
    model=CatBoostClassifier(iterations=90,depth=6,learning_rate=.13,random_seed=42,thread_count=4,allow_writing_files=False,verbose=30)
    model.fit(Pool(X,y,feature_names=fields,thread_count=4))
    model.save_model(output or f'data/window{width}.cbm')
    print(width,n,y.sum(),flush=True)
def evaluate():
    x,y=features(27)
    key=db.execute("""SELECT request_id,count(*) sz,first(user_id) uid,first(n) n
    FROM 'data/train_day27.parquet' t JOIN
    (SELECT q,count(*) n FROM 'data/d27_labels.parquet' GROUP BY q) l
    ON t.request_id=l.q GROUP BY request_id ORDER BY request_id""").fetchnumpy()
    sizes=key['sz']
    starts=np.cumsum(sizes)-sizes
    assert sum(sizes)==len(y) and max(sizes)<=100
    weights=1/np.log2(np.arange(2,12))
    ideal=np.cumsum(weights)[np.minimum(key['n'],10)-1]
    recall=(np.add.reduceat(y,starts)/key['n']).mean()
    loc=np.arange(len(y))-np.repeat(starts,sizes)
    group=np.repeat(np.arange(len(sizes)),sizes)
    labels=np.zeros((len(sizes),100),dtype='int8')
    labels[group,loc]=y
    rows=[]
    results=[]
    for w in [0,1,3,6]:
        if w:
            m=CatBoostClassifier().load_model(f'data/window{w}.cbm')
            assert m.feature_names_==fields
            pred=m.predict(x,prediction_type='RawFormulaVal',thread_count=4)
        else:pred=-loc
        s=np.full(labels.shape,-np.inf)
        s[group,loc]=pred
        best=np.argsort(-s,axis=1,kind='stable')[:,:10]
        hits=np.take_along_axis(labels,best,axis=1)
        nd=(hits*weights).sum(axis=1)/ideal
        results.append(nd)
        rows.append([w,nd.mean(),recall,int((hits.sum(1)>0).sum())])
        print(rows[-1],flush=True)
    print('queries',len(sizes),'users',len(np.unique(key['uid'])))
    with open('windows27.csv','w',newline='') as f:
        csv.writer(f).writerows([['train_days','ndcg10','recall100','hit_queries'],*rows])
    # Парная разница NDCG. Бутстреп по пользователям сохраняет запросы одного покупателя вместе.
    u,inv=np.unique(key['uid'],return_inverse=True)
    counts=np.bincount(inv)
    rng=np.random.default_rng(42)
    for j in [0,1,2]:
        sums=np.bincount(inv,weights=results[3]-results[j])
        ix=rng.integers(len(u),size=(1000,len(u)),dtype='int32')
        diff=sums[ix].sum(1)/counts[ix].sum(1)
        print('6 vs',rows[j][0],np.quantile(diff,[.025,.975]))
if __name__=='__main__':
    for action in sys.argv[1:] or ['1','3','6','eval']:
        if action=='eval': evaluate()
        else: fit(int(action))

