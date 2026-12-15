"""Prepare and score bounded-size partitions for the extended request set."""

from features import C, connect

PARTS = 24


def partition(keys):
    db = connect()
    for k in keys:
        expected = {"a": 10, "n": 16, "l": 1}[k]
        src = f"{k}29" + ("_*" if k != "l" else "") + ".parquet"
        assert len(list(C.glob(src))) == expected
        print("partition", k)
        db.execute(f"""copy (select *,hash(q)%{PARTS} batch from '{C}/{src}') to '{C}/part_{k}'
                    (format parquet, partition_by(batch),overwrite_or_ignore)""")
        print("done", k)
    db.close()


if __name__ == "__main__":
    partition("anl")
