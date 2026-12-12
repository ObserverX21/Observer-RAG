"""建库：chunks 主表 + FTS5 外部内容表 + sqlite-vec 向量表 + 同步触发器。

幂等：已存在的对象会跳过，可以重复运行。
"""
import apsw
import sqlite_vec

import config

FTS = """CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks
         USING fts5(text, content='chunks', content_rowid='id', tokenize='trigram')"""

VEC = """CREATE VIRTUAL TABLE vec_chunks
         USING vec0(chunk_id INTEGER PRIMARY KEY, embedding float[1024])"""

TRIGGERS = [
    """CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
         INSERT INTO fts_chunks(rowid, text) VALUES (new.id, new.text);
       END""",
    """CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
         INSERT INTO fts_chunks(fts_chunks, rowid, text) VALUES('delete', old.id, old.text);
       END""",
    """CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
         INSERT INTO fts_chunks(fts_chunks, rowid, text) VALUES('delete', old.id, old.text);
         INSERT INTO fts_chunks(rowid, text) VALUES (new.id, new.text);
       END""",
]


def init_db(db_path=None):
    db_path = db_path or config.DB_PATH
    con = apsw.Connection(db_path)
    con.enableloadextension(True)
    sqlite_vec.load(con)
    con.enableloadextension(False)
    cur = con.cursor()

    cur.execute("CREATE TABLE IF NOT EXISTS chunks("
                "id INTEGER PRIMARY KEY, text TEXT, source TEXT)")
    cur.execute(FTS)
    for sql in TRIGGERS:
        cur.execute(sql)

    exists = list(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"))
    if not exists:
        cur.execute(VEC)

    n = list(cur.execute("SELECT count(*) FROM chunks"))[0][0]
    con.close()
    print(f"[建库] 就绪：{db_path}（当前 {n} 块）")


if __name__ == "__main__":
    init_db()