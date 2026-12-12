"""Observer RAG —— 终端 REPL、大模型流式调用、检索编排。"""
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time

# 必须在导入 tokenizers 之前设置：本进程会 fork（重算词频 / osascript），
# fork 后再用 Rust 并行分词有死锁风险，也避免 "just got forked" 警告。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import apsw
import gnureadline as readline
import requests
import sqlite_vec
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
import desktop
import search
import server
from config import (BGE_PATH, BGE_RERANK_PATH, DB_PATH, DF_CACHE_PATH,
                    DF_THRESHOLD, HISTORY_CHARS, JINA_PATH, LOG_PATH,
                    LLM_CONNECT_TIMEOUT, LLM_READ_TIMEOUT,
                    MAX_TOKENS, MODEL, REASONING_EFFORT, RERANK_MODEL,
                    THINKING, TOP_N, USE_RERANK)
from search import attach_db_guards, reload_df_cache, retrieve

API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    sys.exit("missing DEEPSEEK_API_KEY")

SYSTEM_PROMPT = config.SYSTEM_PROMPT

global_state = {"last_query": "", "last_answer": ""}
history = []                 # terminal and phone share one sliding window
DB_LOCK = threading.Lock()
CHAT_LOCK = threading.Lock()
ASK_LOCK = threading.Lock()  # one round at a time

# ── 会话统计：只在内存里，进程退出即清零 ──────────────────────────
_T0 = time.time()            # 启动时刻，用于累计运行时长
_ROUNDS = []                 # 最近 10 轮总耗时，画走势
_STATS = {"n": 0}            # 已完成的轮数
_BOOT = {}                   # 启动事实：库块数 / 水印 / 倒排词数
_BLOCKS = "▁▂▃▄▅▆▇█"
_RULE = "─" * 64


def _dur(sec):
    """秒 → 人类可读：41.0s / 2m13s / 1h05m"""
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    return f"{m // 60}h{m % 60:02d}m"


def _uptime(sec):
    """运行时长：12m / 3h12m / 1d3h"""
    if sec < 3600:
        return f"{int(sec // 60)}m"
    if sec < 86400:
        return f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m"
    return f"{int(sec // 86400)}d{int(sec % 86400 // 3600)}h"


def _spark(vals):
    """耗时走势：窗口内归一化到 ▁▂▃▄▅▆▇█ 八档；全等时统一画 ▄。"""
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return "▄" * len(vals)
    return "".join(_BLOCKS[int((v - lo) / (hi - lo) * 7 + 0.5)] for v in vals)


def _timebar(vals, width=24):
    """三段耗时条：检索 ▒ / 精排 ▓ / 生成 █；每段至少 2 格，避免被压没。"""
    total = sum(vals)
    if total <= 0:
        return "░" * width
    raw = [v / total * width for v in vals]
    cells = [int(x) for x in raw]
    for i, v in enumerate(vals):
        if v > 0 and cells[i] < 2:
            cells[i] = 2
    while sum(cells) > width:
        j = max(range(len(cells)), key=lambda k: cells[k])
        cells[j] -= 1
    while sum(cells) < width:
        j = max(range(len(cells)), key=lambda k: raw[k] - cells[k])
        cells[j] += 1
    return "".join(ch * n for ch, n in zip("▒▓█", cells))


def _footer(t_total, t_search, t_rerank, t_gen, ok_ids, bogus, n_final):
    """一轮结束后打印的五行统计。"""
    _ROUNDS.append(t_total)
    del _ROUNDS[:-10]
    n = _STATS["n"]
    avg = sum(_ROUNDS) / len(_ROUNDS)
    info = search.TRACE_INFO
    both, only_vec, only_text = info.get("origin", (0, 0, 0))
    hist_chars = sum(len(m.get("content", "")) for m in history)
    hist_msgs = len(history)

    def _lst(ids):
        return "[" + ", ".join(str(i) for i in ids) + "]" if ids else "[]"

    print(_RULE)
    print(f" 第 {n} 轮  ·  累计 {_uptime(time.time() - _T0)}  ·  "
          f"本轮 {_dur(t_total)}  ·  均 {_dur(avg)}   {_spark(_ROUNDS)}")
    print(f" 耗时  {_timebar([t_search, t_rerank, t_gen])}   "
          f"检索 {t_search:.2f} · 精排 {t_rerank:.2f} · 生成 {t_gen:.2f}")
    print(f" 漏斗  {info.get('n_fts', 0)}/{info.get('n_inv', 0)}/{info.get('n_vec', 0)}"
          f" → {info.get('n_rrf', 0)} → {info.get('cands', 0)} → {n_final}"
          f"   保底 {len(info.get('guaranteed', []))} · 双路 {both} · 向量独有 {only_vec}")
    print(f" 引用  合法 {len(ok_ids)}/{n_final} {_lst(ok_ids)}"
          f"  ·  越界 {len(bogus)} {_lst(sorted(bogus, key=int) if bogus else [])}")
    chunks_n = info.get("db_chunks", _BOOT.get("chunks", "?"))
    watermark = search.DF_CACHE.get("__total_chunks__", "?")
    inverted = len(search.DF_CACHE.get("__inverted_index__", {}))
    pending = (chunks_n - watermark
               if isinstance(chunks_n, int) and isinstance(watermark, int) else "?")
    print(f" 规模  库 {chunks_n} · 水印 {watermark} · 待重建 {pending}"
          f" · 倒排 {inverted:,} · 历史 {hist_chars}字/{hist_msgs}条")
    print(_RULE)

def trim_history(history):
    """从最早开始挤，直到总字符 <= HISTORY_CHARS；防清空，防破坏角色结构。"""
    total_len = sum(len(m["content"]) for m in history)
    while total_len > HISTORY_CHARS and len(history) > 2:
        removed_user = history.pop(0)
        total_len -= len(removed_user["content"])
        
        if history and history[0]["role"] == "assistant":
            removed_ai = history.pop(0)
            total_len -= len(removed_ai["content"])
    return history

def boot_report(load_sec):
    """启动自检：只报真实数字，不报假进度。"""
    try:
        con = apsw.Connection(DB_PATH)
        attach_db_guards(con)
        _BOOT["chunks"] = list(con.cursor().execute("SELECT count(*) FROM chunks"))[0][0]
        con.close()
    except Exception:
        _BOOT["chunks"] = "读取失败"
    try:
        with open(DF_CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        _BOOT["watermark"] = cache.get("__total_chunks__", "?")
        _BOOT["inv"] = len(cache.get("__inverted_index__", {}))
    except Exception:
        _BOOT["watermark"] = "读取失败"
        _BOOT["inv"] = 0

    import platform
    stamp = time.strftime("%Y-%m-%d %H:%M")
    print(_RULE)
    print(f"  Observer{' ' * 20}{stamp} · macOS {platform.mac_ver()[0]}")
    print(f"  模型   BGE-M3 {load_sec:.1f}s │ 精排 {'bge' if USE_RERANK else '关闭'} │ MPS")
    print(f"  记忆   {_BOOT['chunks']} 块 │ 水印 {_BOOT['watermark']} │ 倒排 {_BOOT['inv']:,} 词")
    print(f"  参数   Top{TOP_N} · 滑窗 {HISTORY_CHARS} 字 · DF {DF_THRESHOLD}"
          f" · RRF k={search.RRF_K} · w={search.W_FTS}/{search.W_INV}/{search.W_VEC}"
          f" · 保底 {search.GUARANTEE_VEC}")
    print(_RULE)


print("[启动] 加载 BGE-M3 ...", flush=True)
_t_boot = time.perf_counter()
_MODEL = SentenceTransformer(BGE_PATH, device="mps")
_RERANK = None
if USE_RERANK:
    if RERANK_MODEL == "bge":
        from sentence_transformers import CrossEncoder
        _RERANK = CrossEncoder(BGE_RERANK_PATH, device="mps")
    elif RERANK_MODEL == "jina":
        from FlagEmbedding import FlagReranker
        _RERANK = FlagReranker(JINA_PATH, use_fp16=True, device="mps", trust_remote_code=True)
open(LOG_PATH, "w", encoding="utf-8").close()
boot_report(time.perf_counter() - _t_boot)

class _Spinner:
    """终端思考动画：⠋ 思考 12.4s，单行原地刷新，正文流出前擦掉。"""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label="思考"):
        self.label = label
        self.t0 = time.time()
        self._stop = threading.Event()
        self._th = None
        self._width = 0

    def __enter__(self):
        if sys.stdout.isatty():
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()
        return self

    def _run(self):
        i = 0
        while not self._stop.is_set():
            el = time.time() - self.t0
            text = f"{self.FRAMES[i % len(self.FRAMES)]} {self.label} {el:5.1f}s"
            self._width = max(self._width, len(text))
            sys.stdout.write("\r" + text)
            sys.stdout.flush()
            i += 1
            time.sleep(0.1)

    def clear(self):
        if self._th:
            self._stop.set()
            self._th.join()          # 帧间隔 0.1s，等它写完最后一帧再擦
            self._th = None
            if sys.stdout.isatty():
                sys.stdout.write("\r" + " " * self._width + "\r")
                sys.stdout.flush()

    def __exit__(self, *exc):
        self.clear()


def call_deepseek(messages, is_mobile=False):
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "max_tokens": MAX_TOKENS,
    }
    if THINKING:
        payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = REASONING_EFFORT

    retry = 0
    while retry < 3:
        sp = _Spinner("思考") if not is_mobile else None
        try:
            if sp:
                sp.__enter__()
            with requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                json=payload,
                stream=True, timeout=(LLM_CONNECT_TIMEOUT, LLM_READ_TIMEOUT),
            ) as resp:
                if resp.status_code != 200:
                    if sp:
                        sp.clear()
                    print(f"\n[API 错误 {resp.status_code}] {resp.text[:300]}")
                    return ""
                full = ""
                finish = None
                first = True
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8")
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        choice = json.loads(data)["choices"][0]
                    except Exception:
                        continue
                    finish = choice.get("finish_reason") or finish
                    delta = (choice.get("delta") or {}).get("content") or ""
                    if delta:
                        if first:
                            if sp:
                                sp.clear()
                            first = False
                        if is_mobile:
                            full += delta
                        else:
                            with open(LOG_PATH, "a", encoding="utf-8") as log_f:
                                log_f.write(delta)
                                log_f.flush()
                            full += delta
                            time.sleep(0.5)  # 终端渲染节拍
            if sp:
                sp.clear()
            if not is_mobile:
                print()
            if finish == "length":
                print(f"[!] 回答被截断：达到 max_tokens={MAX_TOKENS}，后面的内容没生成")
            return full
        except Exception as e:
            if sp:
                sp.clear()
            retry += 1
            if retry < 3:
                print(f"\n[!] 网络异常: {e}，5 秒后重试 ({retry}/3)...")
                time.sleep(5)
            else:
                print(f"\n[!] 网络彻底断开，重试 {retry} 次失败，请检查网络或 API Key。")
                return ""

def ask(query, history, is_mobile=False):
    """串行入口：手机和终端共用 ASK_LOCK，一整轮问答排队执行。"""
    with ASK_LOCK:
        return _ask_locked(query, history, is_mobile)


def _ask_locked(query, history, is_mobile=False):
    t_round = time.time()
    print(_RULE)
    print(f" {time.strftime('%H:%M:%S')}  {query}")

    t0 = time.perf_counter()
    try:
        chunks = retrieve(query, model=_MODEL, rerank=_RERANK)
    except Exception as e:
        print(f" ▲ 检索失败  {type(e).__name__}: {e} —— 本轮无参考资料，继续回答")
        chunks = []
    t_search = time.perf_counter() - t0
    t_rerank = search.TRACE_INFO.get("rerank", 0.0)
    t_search = max(0.0, t_search - t_rerank)

    if not chunks:
        print(" ▲ 检索无结果  本轮无参考资料，继续回答")

    final_ids = [cid for cid, _ in chunks]
    valid_ids = {str(cid) for cid, _ in chunks}
    context = "\n\n".join(f"[{cid}] {t}" for cid, t in chunks) or "（本轮无历史语料）"
    import datetime
    now_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dynamic_prompt = SYSTEM_PROMPT
    messages = [{"role": "system", "content": dynamic_prompt}]
    with CHAT_LOCK:
        messages += trim_history(history)
    user_content = f"""【系统当前时间】: {now_time}

<current_user_query>
{query}
</current_user_query>

<reference_material>
{context}
</reference_material>"""
    messages.append({"role": "user", "content": user_content})

    t_g0 = time.perf_counter()
    answer = call_deepseek(messages, is_mobile=is_mobile) or ""
    t_gen = time.perf_counter() - t_g0

    cited = set(re.findall(r"\[(\d+)\]", answer))
    bogus = cited - valid_ids          # 召回集为空时，任何引用都算越界
    ok_ids = [cid for cid in final_ids if str(cid) in cited]
    if desktop.WAVE_ENABLED and final_ids:
        threading.Thread(target=desktop.update_wave, args=(final_ids,), daemon=True).start()

    _STATS["n"] += 1
    _footer(time.time() - t_round, t_search, t_rerank, t_gen, ok_ids, bogus, len(final_ids))
    return answer


def check_rebuild_cache():
    import subprocess, sys, json, apsw
    cache_path = DF_CACHE_PATH
    db_path = DB_PATH
    
    con = apsw.Connection(db_path)
    attach_db_guards(con)
    current_total = list(con.cursor().execute("SELECT count(*) FROM chunks"))[0][0]
    con.close()

    last_total = 0
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
            last_total = cache.get("__total_chunks__", 0)
    except Exception:
        return  # 【核心修复】读不到就直接退出，绝对不能让它去触发重算

    if current_total - last_total >= 50:
        print(f"\n[系统] 新增记忆已达 {current_total - last_total} 条 (触发阈值50)，后台静默重算词频...")
        proc = subprocess.Popen([sys.executable, config.BUILD_DF_SCRIPT],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def _wait_and_reload():
            proc.wait()
            reload_df_cache()

        threading.Thread(target=_wait_and_reload, daemon=True).start()

def save_to_db(text, source=None):
    """把文本写入 real_rag.db 三表（事务），带 source 标签。"""
    import datetime
    src = source or ("live_" + datetime.datetime.now().strftime("%Y_%m"))
    # 生成精确到秒的物理时间戳，并强行注入到文本最前面
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"【记录时间: {now_str}】\n\n{text}"

    # 向量算在锁外：它不依赖 id，慢一点不该挡住别的写入
    vec = _MODEL.encode([text], normalize_embeddings=True)[0]
    blob = struct.pack("1024f", *vec.tolist())

    # 锁内只做三表写入；id 由数据库发号（原子，不用先数一遍 MAX(id)）
    with DB_LOCK:
        con = apsw.Connection(DB_PATH)
        attach_db_guards(con)
        con.enableloadextension(True); sqlite_vec.load(con); con.enableloadextension(False)
        cur = con.cursor()
        try:
            cur.execute("BEGIN")
            cur.execute("INSERT INTO chunks(text, source) VALUES(?,?)", (text, src))
            new_id = con.last_insert_rowid()
            # FTS 由触发器自动同步，这里不用手动
            cur.execute("INSERT INTO vec_chunks(chunk_id, embedding) VALUES(?,?)", (new_id, blob))
            cur.execute("COMMIT")
            con.close()
        except Exception as e:
            try:
                cur.execute("ROLLBACK")
            except Exception:
                pass
            con.close()
            print(f"[!save 失败] {e}")
            return None, None

    check_rebuild_cache()
    return new_id, src


def run_round(text):
    """一轮问答：检索 + 回答 + 记入滑窗。终端四个入口（打字 / !paste / !edit / 空回车）共用。"""
    answer = ask(text, history) or ""
    global_state["last_query"] = text
    global_state["last_answer"] = answer
    if not answer:
        print("[系统] 网络异常或空回复，本轮对话未记入滑窗。")
        return
    with CHAT_LOCK:
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": answer})


def main():
    global history, global_state
    server.start_api_server(ask, save_to_db, global_state, history, CHAT_LOCK)
    print(" !save 存一句 · !save full 存整轮 · !wave 波形 · !sticky 便签")
    print(_RULE + "\n")

    while True:
        try:
            print()                       # 只留一个空行做分隔，不再打印提示符
            q = input().strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出]"); break
        if q.lower() in ("exit", "quit"):
            print("[退出]"); break

        if q == "!paste":
            import subprocess
            try:
                long_text = subprocess.check_output(["pbpaste"]).decode("utf-8").strip()
                if not long_text:
                    print("[!paste] 剪贴板为空")
                    continue
                print(f"\n[剪贴板注入] 已读取 {len(long_text)} 个字符，正在发给大鲸鱼...")
                run_round(long_text)
            except Exception as e:
                print(f"[读取剪贴板失败] {e}")
            continue

        if q == "!edit":
            import subprocess, tempfile, os
            fd, temp_path = tempfile.mkstemp(suffix=".txt", text=True)
            os.close(fd)
            try:
                print("\n[打开草稿箱] 写完按 Ctrl+O 保存（回车确认），再按 Ctrl+X 退出...")
                subprocess.run(["nano", temp_path])
                long_text = open(temp_path, 'r', encoding='utf-8').read().strip()
                if not long_text:
                    print("[!edit] 草稿为空，已取消。")
                    continue
                print(f"\n[读取草稿] 已加载 {len(long_text)} 个字符，正在发给大鲸鱼...")
                run_round(long_text)
            finally:
                os.remove(temp_path)
            continue

        if q == "!wave":
            desktop.WAVE_ENABLED = not desktop.WAVE_ENABLED
            status = "开启" if desktop.WAVE_ENABLED else "关闭"
            print(f"[系统] 心电图模式已{status}")
            continue

        if q == "!sticky":
            desktop.STICKY_ENABLED = not desktop.STICKY_ENABLED
            status = "开启" if desktop.STICKY_ENABLED else "关闭"
            print(f"[系统] 桌面便签流已{status}")
            continue

        if q == "!save":
            if not global_state["last_query"]:
                print("[!save] 没有可保存的上一条消息"); continue
            print(f"\n[待存入·原话] {global_state['last_query'][:300]}")
            if input("确认写入 real_rag.db？(y/N): ").strip().lower() == "y":
                nid, src = save_to_db(global_state["last_query"])
                if nid is not None:
                    print(f"✓ 已存入 id={nid} source={src}")
            global_state["last_query"] = ""
            continue

        if q == "!save full":
            if not global_state["last_query"] or not global_state["last_answer"]:
                print("[!save full] 没有可保存的上一轮完整对话"); continue
            full_text = f"【观测者】: {global_state['last_query']}\n\n【大鲸鱼】: {global_state['last_answer']}"
            print(f"\n[待存入·完整] 共 {len(full_text)} 字")
            print(f"  {global_state['last_query'][:120]}")
            print(f"  ...{global_state['last_answer'][:120]}")
            if input("确认写入 real_rag.db？(y/N): ").strip().lower() == "y":
                import datetime
                src = "live_" + datetime.datetime.now().strftime("%Y_%m") + "_full"
                nid, _ = save_to_db(full_text, source=src)
                if nid is not None:
                    print(f"✓ 已存入 id={nid} source={src}")
            global_state["last_query"] = ""
            global_state["last_answer"] = ""
            continue

        if not q:
            import subprocess
            try:
                clip = subprocess.check_output(["pbpaste"]).decode("utf-8").strip()
                if clip:
                    print(f"\n[空回车触发] 自动读取剪贴板 {len(clip)} 个字符...")
                    run_round(clip)
            except Exception:
                pass
            continue

        run_round(q)

if __name__ == "__main__":
    main()
