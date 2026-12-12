"""极简灌库：文本文件 → 定长切块 → BGE-M3 向量 → 写 chunks + vec_chunks。

用法：
    python ingest.py ~/notes/*.md
    python ingest.py --source live_2026_11 ~/notes/*.md

切块策略故意做得很朴素（按字符定长），你可以按自己的语料改成
按标题、按段落或按语义边界切。FTS 索引由触发器自动同步，不用手写。
"""
import argparse
import glob
import pathlib
import struct

import apsw
import sqlite_vec
from sentence_transformers import SentenceTransformer

import config

CHUNK_SIZE = 800          # 每块字符数（可用 --chunk 覆盖）
BATCH = 16                # 每批提交的块数


def split_text(text, size=CHUNK_SIZE):
    text = text.strip()
    return [text[i:i + size] for i in range(0, len(text), size)
            if len(text[i:i + size].strip()) >= 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="文本文件路径，支持通配符")
    ap.add_argument("--source", default=None, help="来源标签，默认 live_YYYY_MM")
    ap.add_argument("--chunk", type=int, default=CHUNK_SIZE, help="每块字符数，默认 800")
    args = ap.parse_args()

    import datetime
    source = args.source or "live_" + datetime.datetime.now().strftime("%Y_%m")

    files = []
    for p in args.paths:
        files.extend(glob.glob(p))
    if not files:
        print("[灌库] 没有匹配到文件")
        return

    model = SentenceTransformer(config.BGE_PATH, device="mps")
    con = apsw.Connection(config.DB_PATH)
    con.enableloadextension(True)
    sqlite_vec.load(con)
    con.enableloadextension(False)
    cur = con.cursor()

    total = 0
    for path in files:
        text = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
        chunks = split_text(text, args.chunk)
        if not chunks:
            continue
        vecs = model.encode(chunks, normalize_embeddings=True, batch_size=BATCH)
        cur.execute("BEGIN")
        for chunk, vec in zip(chunks, vecs):
            cur.execute("INSERT INTO chunks(text, source) VALUES(?,?)", (chunk, source))
            cid = con.last_insert_rowid()
            blob = struct.pack("1024f", *vec.tolist())
            cur.execute("INSERT INTO vec_chunks(chunk_id, embedding) VALUES(?,?)", (cid, blob))
        cur.execute("COMMIT")
        total += len(chunks)
        print(f"[灌库] {pathlib.Path(path).name}: {len(chunks)} 块")

    con.close()
    print(f"[灌库] 完成，共 {total} 块，source={source}")
    print("[灌库] 记得跑一次 python build_df_cache.py 重建词频与倒排索引")


if __name__ == "__main__":
    main()