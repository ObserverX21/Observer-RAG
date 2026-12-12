import json
import os
import struct
import time

import apsw
import jieba
import sqlite_vec
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from config import (BGE_PATH, BGE_RERANK_PATH, DB_PATH, DF_CACHE_PATH,
                    DF_THRESHOLD, GUARANTEE_VEC, JINA_PATH, RECALL_N,
                    RERANK_MODEL, RRF_K, TOPIC_FILTER, TOP_N, TRACE,
                    TRUNCATE_N, USE_RERANK, W_FTS, W_INV, W_VEC)

try:                      # 紧凑输出开关；False 时回到旧版逐条打印
    from config import TRACE_COMPACT
except ImportError:
    TRACE_COMPACT = True

# 本轮检索的计时与规模，由 ask.py 在渲染底栏时读取（每轮覆写，无累积）
TRACE_INFO = {}


def _row(tag, label, n, items, tail="", sep=" "):
    """阶段行：一行打印，超长由终端自动折行，不在代码里换行。"""
    body = sep.join(items)
    line = f" {tag:<4}{label}{n:>4}  {body}"
    if tail:
        line += f"   {tail}"
    print(line)


def _fold(high, mid, low):
    """折叠行：没进最终名单的条目只报分档计数。"""
    print(f" {'':<8}{'':>4}  其余 {high + mid + low} 条 ▸ 高 {high} · 中 {mid} · 低 {low}")


def _tier(score):
    """sigmoid 后的相关性分档：高 ≥0.85，中 ≥0.60，其余为低。"""
    s = float(score)
    if s >= 0.85:
        return "高", 5
    if s >= 0.60:
        return "中", 3
    return "低", 1


def fts_query(terms):
    """FTS5 表达式：逐词加引号再 OR；词内的双引号翻倍转义。

    `"a" OR "b"` 是「任一命中」，比 `"a b"`（相邻短语）更适合召回。
    """
    return " OR ".join('"%s"' % t.replace('"', '""') for t in terms)

# 加载极速词频缓存
DF_CACHE = {}
if os.path.exists(DF_CACHE_PATH):
    try:
        with open(DF_CACHE_PATH, 'r', encoding='utf-8') as f:
            DF_CACHE = json.load(f)
    except Exception as e:
        print(f"[!] 词频缓存读取失败(可能后台正在重写): {e}")
        DF_CACHE = {}


def reload_df_cache():
    """重算完成后重新读一次缓存，让当前进程立刻用上新数据（不必重启）。"""
    global DF_CACHE
    try:
        with open(DF_CACHE_PATH, 'r', encoding='utf-8') as f:
            DF_CACHE = json.load(f)
        n = DF_CACHE.get("__total_chunks__", "?")
        print(f"[雷达] 缓存已重载：水印 {n}，倒排 {len(DF_CACHE.get('__inverted_index__', {})):,} 词")
        return True
    except Exception as e:
        print(f"[!] 缓存重载失败（后台可能正在写）: {e}")
        return False

# ============ 参数统一在 config.py，本模块只读不改 ============
# DB_PATH / BGE_PATH / JINA_PATH / BGE_RERANK_PATH
# W_FTS / W_VEC / RRF_K / RECALL_N / TOP_N / GUARANTEE_VEC
# DF_THRESHOLD / USE_RERANK / RERANK_MODEL / TRUNCATE_N / TRACE
# ============================================================

# 通用停用词（语言层面的，不含任何领域/项目专有词）
STOPWORDS = set([
    "怎么", "他的", "我的", "为什么", "这个", "那个", "什么", "就是",
    "然后", "可以", "我们", "你们", "他们", "自己", "还是", "一个",
    "现在", "因为", "所以", "但是", "如果", "这样", "一下", "已经",
    "没有", "知道", "觉得", "时候", "东西", "事情", "问题",
    # 结构性角色标签，非语义词，每块必带，必须硬踢
    "观测者", "大鲸鱼",
])

def rrf_merge(*ranked_lists, k=None, weights=None):
    """多路 RRF 融合：每路已按自己的相关性排好序，第 i 名计 weight / (k + i + 1)。

    各路独立召回、平权投票，谁也不会把谁的名额挤掉。
    """
    k = RRF_K if k is None else k
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores = {}
    for weight, ids in zip(weights, ranked_lists):
        for rank, cid in enumerate(ids):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

def query_terms(query):
    """jieba 切词 → 去停用词 → DF 降噪。返回保留词列表（不带引号）。"""
    candidates = [w for w in jieba.lcut(query)
                  if len(w) >= 2 and w not in STOPWORDS and w.strip()]
    kept = []
    dropped = []
    for w in candidates:
        df = DF_CACHE.get(w, 0.0)
        if df >= DF_THRESHOLD:
            dropped.append((w, round(df, 2)))
        else:
            kept.append(w)
    TRACE_INFO["kept"] = list(kept)
    TRACE_INFO["dropped"] = list(dropped)
    if TRACE:
        left = " ".join(kept) if kept else "（无可用词）"
        right = "  ".join(f"{w}({df:.2f})" for w, df in dropped) if dropped else "无"
        print(f" 词   {left:<34}降噪  {right}")
    return kept

def retrieve(query, model=None, rerank="__auto__"):
    """静默检索：返回 [(cid, text), ...]，供 ask.py 复用。"""
    TRACE_INFO.clear()
    t_retrieve = time.perf_counter()
    topic_filter = None
    if TOPIC_FILTER:
        import topic
        query, topic_filter = topic.parse(query)
        if topic_filter:
            print(f"[主题过滤] 已锁定主题: {topic_filter}")
    if model is None:
        model = SentenceTransformer(BGE_PATH, device="mps")
    if rerank == "__auto__":
        if USE_RERANK:
            if RERANK_MODEL == "jina":
                from FlagEmbedding import FlagReranker
                rerank = FlagReranker(JINA_PATH, use_fp16=True, device="mps", trust_remote_code=True)
            elif RERANK_MODEL == "bge":
                rerank = CrossEncoder(BGE_RERANK_PATH, device="mps")
            else:
                raise ValueError(f"未知 RERANK_MODEL: {RERANK_MODEL}")
        else:
            rerank = None

    con = apsw.Connection(DB_PATH)
    try:
        attach_db_guards(con)
        con.enableloadextension(True)
        sqlite_vec.load(con)
        con.enableloadextension(False)
        cur = con.cursor()

        kept = query_terms(query)
        # 实时库块数：复用已打开的连接，一次 count(*) 的代价可忽略
        TRACE_INFO["db_chunks"] = list(cur.execute("SELECT count(*) FROM chunks"))[0][0]
        long_terms = [w for w in kept if len(w) >= 3]
        short_terms = [w for w in kept if len(w) == 2]

        # —— ① FTS：trigram 分词器只认 ≥3 个字符 ——
        t_stage = time.perf_counter()
        fts_ids = []
        fts_rank = {}
        if long_terms:
            try:
                fts_rows = list(cur.execute(
                    "SELECT rowid, rank FROM fts_chunks WHERE fts_chunks MATCH ? ORDER BY rank LIMIT ?",
                    (fts_query(long_terms), RECALL_N)))
            except Exception as e:
                print(f" ▲ FTS 语法  {e} —— 本轮跳过文本通道")
                fts_rows = []
            fts_ids = [r[0] for r in fts_rows]
            fts_rank = {cid: i for i, (cid, _) in enumerate(fts_rows)}
        TRACE_INFO["fts"] = time.perf_counter() - t_stage
        if TRACE:
            if TRACE_COMPACT:
                _row("①", "文本", len(fts_ids), [str(c) for c in fts_ids])
            elif long_terms:
                print(f"\n=== ① FTS 粗筛 {len(fts_ids)} 条（trigram，≥3 字: {long_terms}）===")
                for i, (cid, rk) in enumerate(fts_rows):
                    print(f"  {i+1:>2}. id={cid:<6} bm25={rk:+.4f}")
            else:
                print("\n=== ① FTS 粗筛 0 条（本轮没有 ≥3 字的词，trigram 匹配不了 2 字）===")

        # —— ①b 2 字词走倒排索引（独立成一路，不占 FTS 的名额）——
        #     轮转取值：每个词先取第 1 条，再取第 2 条……避免第一个词把名额占满
        inv_ids = []
        inv_rank = {}
        hit_word = {}
        t_stage = time.perf_counter()
        if short_terms:
            inv = DF_CACHE.get("__inverted_index__", {})
            lists = [(w, inv.get(w, [])) for w in short_terms]
            depth = 0
            while len(inv_ids) < RECALL_N and any(depth < len(l) for _, l in lists):
                for w, l in lists:
                    if depth < len(l):
                        cid = l[depth]
                        if cid not in inv_rank:
                            inv_rank[cid] = len(inv_ids)
                            inv_ids.append(cid)
                            hit_word[cid] = w
                            if len(inv_ids) >= RECALL_N:
                                break
                depth += 1
        TRACE_INFO["inv"] = time.perf_counter() - t_stage
        if TRACE:
            if TRACE_COMPACT:
                _row("①b", "倒排", len(inv_ids),
                     [f"{c}←{hit_word.get(c, '?')}" for c in inv_ids])
            elif short_terms:
                print(f"\n=== ①b 倒排 2 字词 {len(inv_ids)} 条（轮转取值）===")
                for i, cid in enumerate(inv_ids):
                    print(f"  {i+1:>2}. id={cid:<6} <- {hit_word.get(cid, '?')}")

        # —— ①c 两路索引都空（例如缓存缺失）时，LIKE 兜底一次 ——
        if not fts_ids and not inv_ids and kept:
            t_stage = time.perf_counter()
            for w in kept:
                rows = list(cur.execute(
                    "SELECT id FROM chunks WHERE text LIKE ? LIMIT ?", (f"%{w}%", RECALL_N)))
                for r in rows:
                    if r[0] not in fts_ids:
                        fts_ids.append(r[0])
                if len(fts_ids) >= RECALL_N:
                    break
            fts_ids = fts_ids[:RECALL_N]
            fts_rank = {cid: i for i, cid in enumerate(fts_ids)}
            TRACE_INFO["fts"] = TRACE_INFO.get("fts", 0.0) + (time.perf_counter() - t_stage)
            if TRACE:
                if TRACE_COMPACT:
                    _row("①c", "兜底", len(fts_ids), [str(c) for c in fts_ids])
                else:
                    print(f"\n=== ①c LIKE 兜底 {len(fts_ids)} 条 ===")
                    for i, cid in enumerate(fts_ids):
                        print(f"  {i+1:>2}. id={cid:<6}")

        t_stage = time.perf_counter()
        qvec = model.encode([query], normalize_embeddings=True)[0]
        qblob = struct.pack("1024f", *qvec.tolist())
        vec_rows = list(cur.execute(
            "SELECT chunk_id, distance FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (qblob, RECALL_N)))
        vec_ids = [r[0] for r in vec_rows]
        vec_rank = {cid: i for i, cid in enumerate(vec_ids)}
        TRACE_INFO["vec"] = time.perf_counter() - t_stage
        if TRACE:
            if TRACE_COMPACT:
                _row("②", "向量", len(vec_ids), [str(c) for c in vec_ids])
            else:
                print(f"\n=== ② 向量粗筛 {len(vec_ids)} 条 ===")
                for i, (cid, dist) in enumerate(vec_rows):
                    print(f"  {i+1:>2}. id={cid:<6} dist={dist:.4f}")

        t_stage = time.perf_counter()
        merged = rrf_merge(fts_ids, inv_ids, vec_ids,
                           weights=[W_FTS, W_INV, W_VEC])
        rrf_top = [cid for cid, _ in merged]
        TRACE_INFO["rrf"] = time.perf_counter() - t_stage
        if TRACE:
            if TRACE_COMPACT:
                _row("③", "融合", len(merged), [str(cid) for cid, _ in merged])
            else:
                maps = (("fts", fts_rank), ("inv", inv_rank), ("vec", vec_rank))
                print(f"\n=== ③ RRF 融合 {len(merged)} 条"
                      f"（fts {len(fts_ids)} + inv {len(inv_ids)} + vec {len(vec_ids)}，"
                      f"k={RRF_K}，w={W_FTS}/{W_INV}/{W_VEC}）===")
                for i, (cid, sc) in enumerate(merged):
                    src = " + ".join(f"{n}#{m[cid]+1}"
                                     for n, m in maps if cid in m)
                    print(f"  {i+1:>2}. id={cid:<6} rrf={sc:.6f}  <- {src}")
        guaranteed = vec_ids[:GUARANTEE_VEC]
        final_candidates = []
        for cid in guaranteed + rrf_top:
            if cid not in final_candidates:
                final_candidates.append(cid)
        top15 = final_candidates[:RECALL_N]
        TRACE_INFO["cands"] = len(top15)
        TRACE_INFO["guaranteed"] = guaranteed

        if TRACE:
            if TRACE_COMPACT:
                _row("④", "候选", len(top15),
                     [f"{c}*" if c in guaranteed else str(c) for c in top15],
                     tail=f"保底 {len(guaranteed)}")
            else:
                print(f"\n=== ④ 候选池 {len(top15)} 条（上限 {RECALL_N}，向量 Top{GUARANTEE_VEC} 保底在前）===")
                for i, cid in enumerate(top15):
                    tag = " [向量保底]" if cid in guaranteed else ""
                    print(f"  #{i+1:<2} id={cid:<6}{tag}")

        # === 主题锚点（默认关闭，见 config.TOPIC_FILTER / topic.py）===
        if TOPIC_FILTER and topic_filter:
            import topic
            anchor_id = topic.anchor(cur, qvec, topic_filter)
            if anchor_id is not None:
                print(f"[保底] 已强制锁定主题内最优块 id={anchor_id}")
                if anchor_id in top15:
                    top15.remove(anchor_id)
                top15.insert(0, anchor_id)
                top15 = top15[:RECALL_N]
                print(f"[候选] Top{RECALL_N} 名单: {top15}")

        if not top15:
            TRACE_INFO["retrieve"] = time.perf_counter() - t_retrieve
            return []

        placeholders = ",".join("?" * len(top15))
        text_map = {}
        for cid, text, source in cur.execute(f"SELECT id, text, source FROM chunks WHERE id IN ({placeholders})", top15):
            text_map[cid] = f"[来源: {source}] {text}"

        cand_ids = [cid for cid in top15 if cid in text_map]
        t_rerank = time.perf_counter()
        if USE_RERANK:
            pairs = [[query, (text_map[cid][:TRUNCATE_N] if TRUNCATE_N else text_map[cid])] for cid in cand_ids]
            if RERANK_MODEL == "bge":
                scores = rerank.predict(pairs, batch_size=1)
            else:
                scores = rerank.compute_score(pairs)
            ranked = sorted(zip(cand_ids, scores), key=lambda x: x[1], reverse=True)
            TRACE_INFO["rerank"] = time.perf_counter() - t_rerank
            if TRACE:
                if TRACE_COMPACT:
                    head = [(cid, float(sc)) for cid, sc in ranked[:TOP_N]]
                    items = []
                    for cid, sc in head:
                        tier, cells = _tier(sc)
                        items.append(f"{cid} {tier} {'█' * cells}{'░' * (5 - cells)} {sc * 100:.0f}%")
                    _row("⑤", "精排", len(ranked), items, sep="   ")
                    rest = [float(sc) for _, sc in ranked[TOP_N:]]
                    if rest:
                        hi = sum(1 for s in rest if s >= 0.85)
                        mi = sum(1 for s in rest if 0.60 <= s < 0.85)
                        _fold(hi, mi, len(rest) - hi - mi)
                else:
                    dt = TRACE_INFO["rerank"]
                    print(f"\n=== ⑤ 精排打分 {len(ranked)} 条（batch=1，截断={TRUNCATE_N}，耗时 {dt:.2f}s）===")
                    for cid, sc in ranked:
                        tag = " [向量保底]" if cid in guaranteed else ""
                        print(f"  id={cid:<6} score={float(sc):+.4f}{tag}")
        else:
            ranked = [(cid, 0.0) for cid in cand_ids]
            TRACE_INFO["rerank"] = time.perf_counter() - t_rerank
            if TRACE:
                print("\n=== ⑤ 精排未启用：保持候选池顺序 ===")

        final = [(cid, text_map[cid]) for cid, _ in ranked[:TOP_N]]
        score_map = {cid: float(sc) for cid, sc in ranked}
        TRACE_INFO["n_fts"] = len(fts_ids)
        TRACE_INFO["n_inv"] = len(inv_ids)
        TRACE_INFO["n_vec"] = len(vec_ids)
        TRACE_INFO["n_rrf"] = len(merged)
        TRACE_INFO["final"] = [cid for cid, _ in final]
        TRACE_INFO["scores"] = score_map

        # 终选块分别被几路召回到：≥2 路 = 双路，仅向量，仅文本
        both = only_vec = only_text = 0
        for cid in TRACE_INFO["final"]:
            hit = (cid in fts_rank) + (cid in inv_rank) + (cid in vec_rank)
            if hit >= 2:
                both += 1
            elif cid in vec_rank:
                only_vec += 1
            else:
                only_text += 1
        TRACE_INFO["origin"] = (both, only_vec, only_text)

        if TRACE:
            if TRACE_COMPACT:
                _row("⑥", "最终", len(final),
                     [f"{cid} {score_map.get(cid, 0.0):.3f}" for cid, _ in final],
                     sep=" │ ")
            else:
                print(f"\n=== ⑥ 最终送 LLM 的 {len(final)} 条 ===")
                for i, (cid, _) in enumerate(final):
                    print(f"  {i+1}. id={cid}")
                dropped = [cid for cid, _ in ranked[TOP_N:]]
                if dropped:
                    print(f"  落选 {len(dropped)} 条: {dropped}")
        TRACE_INFO["retrieve"] = time.perf_counter() - t_retrieve
        return final

    finally:
        try:
            con.close()
        except Exception:
            pass


def attach_db_guards(con, busy_ms=5000, query_sec=5.0):
    import time
    con.setbusytimeout(busy_ms)
    st = {"t0": time.time()}
    def _ex(*a):
        st["t0"] = time.time()
        return True
    def _pr():
        return (time.time() - st["t0"]) > query_sec
    con.setexectrace(_ex)
    con.setprogresshandler(_pr, 1000)
    return con

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "观测者怎么吐槽他的实验搭档"
    result = retrieve(q)
    if not result:
        print("两路都没召回，结束。")
    for cid, text in result:
        print()
        print(f"chunk_id={cid}")
        print(text[:150])
        print("-" * 50)
