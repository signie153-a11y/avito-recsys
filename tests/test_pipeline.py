"""Regression tests using synthetic events. Run with python -m unittest discover -s tests."""

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import duckdb
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import TOP100
from funnel import DAY, evaluate, label_engagement
from history import co_views, label_requests, shortlist, training_pairs


class TestPipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(chdir(tmp.name))
        for name in (
            "data",
            "work/shared",
            "work/history",
            "work/fitted",
            "work/retrieval",
            "work/scored",
            "output",
        ):
            Path(name).mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.sql = self.db.execute

    def test_past_and_future(self):
        # One anchor. Other user views make items known before T.
        # 2 is contacted at T with no buyer view, 3 was already contacted,
        # 4 receives a contact at T+24h, 5 is only viewed after T.
        self.sql(f"""copy (select user_id,item_id,event_type,dt-{DAY} event_time_offset_us,
            1 microcat_id,3 region_id,4 location_id from (values
            (7,1,'view',-1),(8,1,'view',-50),(8,2,'view',-35),(8,4,'view',-30),
            (8,5,'view',-15),(7,3,'first_text_message',-10),
            (7,1,'first_text_message',1),(7,2,'first_text_message',0),
            (7,2,'first_text_message',1),(7,3,'first_text_message',1),
            (7,4,'first_text_message',{DAY}),(7,5,'view',5))
            h(user_id,item_id,event_type,dt)) to 'data/history.parquet'""")
        for stage in (label_requests, co_views, shortlist, training_pairs):
            stage(28)
        self.assertEqual(
            self.sql("select item_id from 'work/history/d28_labels.parquet'").fetchall(), [(2,)]
        )
        self.assertEqual(
            self.sql(
                "select candidate_item_id from 'work/history/train_day28.parquet' order by 1"
            ).fetchall(),
            [(2,), (4,), (5,)],
        )
        self.sql("""copy (select request_id q,candidate_item_id item_id,target from 'work/history/train_day28.parquet')
            to 'work/retrieval/x28.parquet'""")
        self.sql("copy (from 'work/history/d28_req.parquet') to 'work/shared/rq28.parquet'")
        label_engagement(self.db, 28)
        self.assertEqual(
            self.sql(
                "select item_id,target,engaged from 'work/fitted/engaged28.parquet' order by 1"
            ).fetchall(),
            [(2, 1, 1), (4, 0, 0), (5, 0, 1)],
        )

    def test_full_denominator(self):
        self.sql("copy (from (values (1,7),(1,8),(2,9)) y(q,item_id)) to 'work/shared/y28.parquet'")
        self.sql("copy (from (values (1,3),(2,3)) a(q,user_id)) to 'work/shared/rq28.parquet'")
        pred = pd.DataFrame(
            {"q": [1, 1], "item_id": [10, 7], "score": [0.6, 0.6], "target": [0, 1]}
        )
        result = evaluate(self.db, 28, pred)
        self.assertEqual(list(result.recall), [0.5, 0])
        self.assertAlmostEqual(result.ndcg[0], 1 / (1 + 1 / math.log2(3)))
        self.assertEqual(result.ndcg[1], 0)

    def test_fusion(self):
        rows = self.sql(f"""with c as (select 1 q,i item_id,i p1,null nr,null ar from range(1,101) t(i)
           union all select 1,101,null,1,null)
           select item_id from c {TOP100}""").fetchall()
        self.assertEqual(len(rows), 100)
        self.assertIn((101,), rows)
        self.assertNotIn((100,), rows)

    def test_models(self):
        def names(file):
            return CatBoostClassifier().load_model(str(ROOT / "models" / file)).feature_names_

        self.assertEqual(names("interest.cbm"), names("contact.cbm"))
        for f in ("interest.cbm", "i2i.cbm"):
            self.assertFalse(
                set(names(f)) & {"q", "item_id", "user_id", "target", "engaged", "request_id"}
            )

    def test_short_export_and_rejected_duplicates(self):
        with duckdb.connect("work/full.duckdb") as db:
            db.execute("""create table req as select 1 q,'r' request_id,3 user_id,0 anchor,-1 atime,1 microcat_id,1 region_id;
                create table pool as select i item_id,1 microcat_id,1 region_id from range(-2,1) f(i);
                create table pers as select 3 user_id,1 item_id,null tm where false;
                copy pool to 'data/catalog.parquet';
                copy (select 3 user_id,1 item_id,'view' event_type) to 'data/history.parquet'""")
            for suffix in ("", "_extra"):
                db.execute(f"""copy (select request_id,user_id,anchor anchor_item_id,atime anchor_view_offset_us
                            from req) to 'data/requests{suffix}.parquet'""")
            for i in range(24):
                db.execute(f"""copy (select 1 q,item_id,-item_id place from pool where item_id<0 and {i}=0)
                           to 'work/scored/result_{i}.parquet'""")
        cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / "src/export.py")]
        valid = subprocess.run(
            cmd, check=False, capture_output=True, encoding="utf-8", errors="replace"
        )
        self.assertEqual(valid.returncode, 0, valid.stderr)
        for suffix in ("", "_extra"):
            with open(f"output/answer{suffix}.csv", encoding="utf8") as stream:
                self.assertEqual(
                    list(csv.reader(stream)), [["request_id", "item_ids"], ["r", "-1 -2"]]
                )

        invalid_lists = {
            "duplicate": "(-1,1),(-1,2)",
            "anchor": "(0,1),(-2,2)",
            "unknown_item": "(-3,1),(-2,2)",
            "missing_eligible_item": "(-1,1)",
            "gap_in_ranks": "(-1,1),(-2,3)",
        }
        for reason, values in invalid_lists.items():
            with self.subTest(reason=reason):
                self.sql(f"""copy (select 1 q,item_id,place from (values {values}) t(item_id,place))
                         to 'work/scored/result_0.parquet'""")
                bad = subprocess.run(
                    cmd, check=False, capture_output=True, encoding="utf-8", errors="replace"
                )
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("AssertionError", bad.stderr)
