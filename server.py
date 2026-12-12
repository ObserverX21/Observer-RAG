"""Observer RAG —— 局域网 HTTP API（给手机快捷指令用）。"""
import json
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import config
import desktop
from config import API_PORT, API_TOKEN, JOB_TTL, MAX_BODY

JOBS = {}
JOBS_LOCK = threading.Lock()
_DEP = {}   # start_api_server 注入：ask / save / state / history / chat_lock



def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()

def _prune_jobs():
    now = time.time()
    with JOBS_LOCK:
        # 只淘汰已完成的任务；pending 一律保留，避免长思考期间被误删
        for k in [k for k, v in JOBS.items()
                  if v.get("status") != "pending" and now - v.get("t", now) > JOB_TTL]:
            JOBS.pop(k, None)


def _new_job():
    _prune_jobs()
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {"status": "pending", "t": time.time()}
    return jid


def _run_job(jid, text):
    """后台跑一整轮问答；结果写进 JOBS，客户端来取。"""
    try:
        # 收到 query：立刻翻译并建黄便签（与模型推理并行）
        if desktop.STICKY_ENABLED:
            threading.Thread(target=desktop.query_note_pipeline, args=(text,), daemon=True).start()

        ans = _DEP["ask"](text, _DEP["history"], is_mobile=True)
        if not ans or not ans.strip():
            with JOBS_LOCK:
                JOBS[jid] = {"status": "error", "error": "api_returned_empty", "t": time.time()}
            return
        _DEP["state"]["last_query"] = text
        _DEP["state"]["last_answer"] = ans
        with _DEP["chat_lock"]:
            _DEP["history"].append({"role": "user", "content": text})
            _DEP["history"].append({"role": "assistant", "content": ans})
        if desktop.STICKY_ENABLED:
            threading.Thread(target=desktop.answer_note_pipeline, args=(ans,), daemon=True).start()
        with JOBS_LOCK:
            JOBS[jid] = {"status": "done", "answer": ans, "t": time.time()}
    except Exception as e:
        print(f"[!] 任务异常: {e}")
        with JOBS_LOCK:
            JOBS[jid] = {"status": "error", "error": str(e), "t": time.time()}


class RAGHandler(BaseHTTPRequestHandler):
    timeout = 30
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, data):
        try:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            pass

    def _token_ok(self):
        """Token 可以放请求头，也可以放 URL 参数（手机快捷指令设不了头）。"""
        if self.headers.get("X-Token", "") == API_TOKEN:
            return True
        q = parse_qs(urlparse(self.path).query)
        return (q.get("token") or [""])[0] == API_TOKEN

    def _result_payload(self, jid):
        """按 job id 查任务，返回给客户端的字典；不存在返回 None。"""
        with JOBS_LOCK:
            job = JOBS.get(jid)
        if job is None:
            return None
        out = {"status": job["status"]}
        if job["status"] == "done":
            out["answer"] = job["answer"]
        elif job["status"] == "error":
            out["error"] = job["error"]
        return out

    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/ask", "/result"):
            self._send_json(404, {"error": "not_found"})
            return

        if not self._token_ok():
            self._send_json(403, {"error": "forbidden"})
            return
        
        cl_str = self.headers.get("Content-Length", "")
        if not cl_str.isdigit() or int(cl_str) > MAX_BODY:
            self._send_json(400, {"error": "bad_content_length"})
            return
        cl = int(cl_str)
        
        try:
            raw = self.rfile.read(cl)
            if len(raw) != cl:
                self._send_json(400, {"error": "incomplete_body"})
                return
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "bad_json"})
            return

        try:
            if path == "/result":
                jid = (data.get("job") or "").strip()
                payload = self._result_payload(jid)
                if payload is None:
                    self._send_json(404, {"error": "no_such_job"})
                else:
                    self._send_json(200, payload)
                return

            action = data.get("action")
            if action == "save":
                # 直接调用 save_to_db 落库，绝不触发 input()
                lq = _DEP["state"].get("last_query", "")
                la = _DEP["state"].get("last_answer", "")
                if not lq or not la:
                    self._send_json(200, {"no_content": True})
                    return

                import datetime
                src = "live_" + datetime.datetime.now().strftime("%Y_%m") + "_full_mobile"
                full_text = f"【观测者】: {lq}\n\n【大鲸鱼】: {la}"
                nid, _ = _DEP["save"](full_text, source=src)

                if nid is not None:
                    _DEP["state"]["last_query"] = ""
                    _DEP["state"]["last_answer"] = ""
                    self._send_json(200, {"saved": nid})
                else:
                    self._send_json(200, {"db_failed": True})
                return

            text = data.get("text", "").strip()
            if not text:
                self._send_json(400, {"error": "empty_text"})
                return

            # 同步模式（curl 自测用）：请求里带 "sync": true
            if data.get("sync"):
                if desktop.STICKY_ENABLED:
                    threading.Thread(target=desktop.query_note_pipeline, args=(text,), daemon=True).start()
                ans = _DEP["ask"](text, _DEP["history"], is_mobile=True)
                if not ans or not ans.strip():
                    self._send_json(500, {"error": "api_returned_empty"})
                    return
                _DEP["state"]["last_query"] = text
                _DEP["state"]["last_answer"] = ans
                with _DEP["chat_lock"]:
                    _DEP["history"].append({"role": "user", "content": text})
                    _DEP["history"].append({"role": "assistant", "content": ans})
                if desktop.STICKY_ENABLED:
                    threading.Thread(target=desktop.answer_note_pipeline, args=(ans,), daemon=True).start()
                self._send_json(200, {"answer": ans})
                return

            # 异步模式（默认）：0.2 秒内返回 job id，结果靠 GET /result 取
            jid = _new_job()
            threading.Thread(target=_run_job, args=(jid, text), daemon=True).start()
            self._send_json(200, {"job": jid, "status": "pending"})

        except Exception as e:
            print(f"[!] 网络线程异常拦截: {e}")
            self._send_json(500, {"error": "internal_server_error"})

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/result":
            self._send_json(404, {"error": "not_found"})
            return
        if not self._token_ok():
            self._send_json(403, {"error": "forbidden"})
            return
        jid = (parse_qs(parsed.query).get("job") or [""])[0]
        # 长轮询：最多挂 wait 秒（上限 60，必须小于快捷指令的超时），一有结果立刻返回
        try:
            wait_s = int((parse_qs(parsed.query).get("wait") or ["0"])[0] or 0)
        except Exception:
            wait_s = 0
        wait_s = max(0, min(wait_s, 60))
        deadline = time.time() + wait_s
        while True:
            payload = self._result_payload(jid)
            if payload is None:
                self._send_json(404, {"error": "no_such_job"})
                return
            if payload["status"] != "pending" or time.time() >= deadline:
                break
            time.sleep(0.2)
        self._send_json(200, payload)

def start_api_server(ask_fn, save_fn, state, history, chat_lock):
    _DEP.update({"ask": ask_fn, "save": save_fn, "state": state,
                 "history": history, "chat_lock": chat_lock})
    ip = get_local_ip()
    try:
        server = ThreadingHTTPServer(("0.0.0.0", API_PORT), RAGHandler)
        server.daemon_threads = True
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"  服务   ◇ http://{ip}:{API_PORT}/ask │ 令牌 {API_TOKEN[:8]}…")
    except OSError as e:
        print(f" ▲ 端口警告  {API_PORT} 被占用，API 服务未启动: {e}")


