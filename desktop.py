"""Observer RAG —— 桌面便签流 + Grapher 波形（macOS 专属，删掉不影响主流程）。"""
import ctypes
import math
import os
import statistics
import subprocess
import threading
import time

import apsw

import config
from config import (DB_PATH, STICKY_H_MAX, STICKY_MAX, STICKY_PAD_X,
                    STICKY_PAD_Y, STICKY_TIGHT)
from search import attach_db_guards

WAVE_ENABLED = False
STICKY_ENABLED = False
STICKY_LOCK = threading.Lock()
last_wave_time = 0.0
def update_wave(final_ids):
    """把本轮检索的分布画成波形：后台线程跑，不阻塞回答、不占请求线程。"""
    # === 新增：AppleScript 心电图注入 ===
    import time, math, subprocess, apsw
    now = time.time()
    if now - globals().get('last_wave_time', 0) > 2.0:
        globals()['last_wave_time'] = now
        
        if final_ids:
            R = max(final_ids) - min(final_ids)
        else:
            R = 0
        
        MaxID = 1
        try:
            con_wave = apsw.Connection(DB_PATH)
            attach_db_guards(con_wave)
            MaxID = list(con_wave.cursor().execute("SELECT COALESCE(MAX(id), 1) FROM chunks"))[0][0]
            con_wave.close()
        except Exception:
            pass
        
        A = 3.0 * math.sqrt(R / MaxID) if MaxID > 0 else 0.0
        amplitude = str(round(A, 2))
        
        # 计算中位数作为角速度 omega
        import statistics
        if final_ids:
            median_id = statistics.median(final_ids)
        else:
            median_id = 0
        omega = 5.0 * median_id / MaxID if MaxID > 0 else 0.0
        omega_str = str(round(omega, 4))
        
        print(f" {time.strftime('%H:%M:%S')}  ≈ 波形  R={R} 中位={median_id} Max={MaxID} A={amplitude} ω={omega_str}")
        
        # 1. 激活 Grapher 到前台
        subprocess.run(["osascript", "-e", 'tell application "Grapher" to activate'], check=False)
        time.sleep(0.5)
        
        # 2. 调用底层 CoreGraphics 发送真实的物理鼠标点击 (970, 140)
        import ctypes
        cg = ctypes.CDLL('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
        
        class CGPoint(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]
            
        pt = CGPoint(970.0, 140.0)
        
        # 【守门人救命补丁】严格声明参数与返回值类型，防止 64 位指针被截断导致段错误
        cg.CGWarpMouseCursorPosition.argtypes = [CGPoint]
        cg.CGWarpMouseCursorPosition.restype = ctypes.c_int32
        
        cg.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32]
        cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cg.CGEventPost.restype = None
        
        cg.CFRelease.argtypes = [ctypes.c_void_p]
        cg.CFRelease.restype = None
        
        # 移动鼠标并执行物理按压
        cg.CGWarpMouseCursorPosition(pt)
        time.sleep(0.1)
        
        down = cg.CGEventCreateMouseEvent(None, 1, pt, 0) # 1 = kCGEventLeftMouseDown
        cg.CGEventPost(0, down)
        if down: cg.CFRelease(down)
        
        time.sleep(0.05)
        
        up = cg.CGEventCreateMouseEvent(None, 2, pt, 0)   # 2 = kCGEventLeftMouseUp
        cg.CGEventPost(0, up)
        if up: cg.CFRelease(up)
        
        # 给老古董一点点响应物理点击的时间
        time.sleep(0.4)
        
        # 3. 键盘全选并覆盖输入公式
        applescript = f"""
tell application "System Events"
	tell process "Grapher"
		keystroke "a" using command down
		delay 0.1
		keystroke "y = {amplitude} * sin({omega_str} * x)"
		delay 0.1
		key code 36
	end tell
end tell
"""
        try:
            subprocess.run(["osascript", "-e", applescript], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass




NOTE_SCRIPT = """
use framework "AppKit"
use scripting additions

on run argv
    set txt to item 1 of argv
    set colorNo to (item 2 of argv) as integer
    set maxN to (item 3 of argv) as integer
    set tight to (item 4 of argv) as real
    set padX to (item 5 of argv) as real
    set padY to (item 6 of argv) as real
    set hmax to (item 7 of argv) as real

    -- 尺寸
    set s to current application's NSString's stringWithString:txt
    set f to current application's NSFont's systemFontOfSize:13.0
    set attrs to current application's NSDictionary's dictionaryWithObject:f forKey:(current application's NSFontAttributeName)
    set rw to s's boundingRectWithSize:{10000, 100} options:(current application's NSStringDrawingUsesLineFragmentOrigin) attributes:attrs context:(missing value)
    set nw to (item 1 of item 2 of rw) as real

    if (nw + 2 * padX) <= tight then
        set w to nw + 2 * padX
        if w < 120 then set w to 120
    else
        set w to tight
    end if

    set rh to s's boundingRectWithSize:{(w - 2 * padX), 10000} options:(current application's NSStringDrawingUsesLineFragmentOrigin) attributes:attrs context:(missing value)
    set h to ((item 2 of item 2 of rh) as real) + padY
    if h < 50 then set h to 50
    if h > hmax then set h to hmax

    set the clipboard to txt
    tell application "Stickies" to activate
    delay 0.2

    tell application "System Events"
        tell process "Stickies"
            set frontmost to true
            delay 0.2

            -- 确认真的在前台，否则一个按键都不发
            set okFront to false
            repeat 10 times
                if frontmost then
                    set okFront to true
                    exit repeat
                end if
                set frontmost to true
                delay 0.1
            end repeat
            if okFront is false then return "NO_FRONT"

            -- 到上限先清最老
            repeat with i from 1 to 10
                if (count of windows) < maxN then exit repeat
                perform action "AXRaise" of window -1
                delay 0.15
                keystroke "a" using command down
                delay 0.1
                key code 51
                delay 0.1
                keystroke "w" using command down
                delay 0.25
            end repeat
            if (count of windows) >= maxN then return "CLEAN_FAIL"

            -- 新建 → 立刻置顶 → 粘贴 → 上色 → 设尺寸
            keystroke "n" using command down
            delay 0.45
            keystroke "f" using {option down, command down}
            delay 0.25
            keystroke "v" using command down
            delay 0.4
            keystroke (colorNo as string) using command down
            delay 0.2
            set size of window 1 to {w, h}
            set actual to size of window 1
        end tell
    end tell

    return ((round w) as string) & "x" & ((round h) as string) & "  →  " & ((item 2 of actual) as string)
end run
"""

ARRANGE_SCRIPT = """
tell application "Stickies" to activate
delay 0.15
tell application "System Events"
    tell process "Stickies"
        set frontmost to true
        delay 0.15

        set okFront to false
        repeat 10 times
            if frontmost then
                set okFront to true
                exit repeat
            end if
            set frontmost to true
            delay 0.1
        end repeat
        if okFront is false then return "NO_FRONT"

        try
            keystroke "f" using {command down, shift down}
            return "OK"
        on error errMsg
            return "FAIL: " & errMsg
        end try
    end tell
end tell
"""


def translate_text(text):
    """快捷指令翻译：中→英，文件进出。失败返回空串。"""
    tid = threading.get_ident()
    inp, outp = f"/tmp/whale_in_{tid}.txt", f"/tmp/whale_out_{tid}.txt"
    try:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)
        with open(inp, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.run(["shortcuts", "run", "TranslateText", "-i", inp, "-o", outp],
                       check=True, capture_output=True, timeout=10)
        if not os.path.exists(outp):
            return ""
        with open(outp, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception as e:
        print(f"[便签] 翻译失败: {e}")
        return ""
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except:
                    pass


def _sticky_note(en_text, color_no):
    """建一张便签。返回是否成功。"""
    args = ["osascript", "-", en_text, str(color_no), str(STICKY_MAX),
            str(STICKY_TIGHT), str(STICKY_PAD_X), str(STICKY_PAD_Y), str(STICKY_H_MAX)]
    try:
        r = subprocess.run(args, input=NOTE_SCRIPT.encode("utf-8"),
                           capture_output=True, check=True, timeout=20)
        out = (r.stdout or b"").decode("utf-8", "ignore").strip()
        if out == "NO_FRONT":
            print("[便签] 抢不到前台，本轮跳过")
            return False
        if out == "CLEAN_FAIL":
            print("[便签] 清理失败（弹了保存框？）")
            return False
        print(f"[便签] {out}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[便签] 创建失败: {(e.stderr or b'').decode('utf-8', 'ignore').strip()}")
    except Exception as e:
        print(f"[便签] 创建失败: {e}")
    return False


def _sticky_arrange():
    try:
        r = subprocess.run(["osascript", "-"], input=ARRANGE_SCRIPT.encode("utf-8"),
                           capture_output=True, check=True, timeout=10)
        out = (r.stdout or b"").decode("utf-8", "ignore").strip()
        if out == "NO_FRONT":
            print("[便签] 抢不到前台，跳过排列")
        elif out.startswith("FAIL"):
            print(f"[便签] 排列失败: {out}")
    except Exception as e:
        print(f"[便签] 排列失败: {e}")


def query_note_pipeline(text):
    """翻译 query → 立刻建黄便签（趁模型还在思考，不占回答时间）。"""
    en_q = translate_text(text)
    if not en_q:
        return
    with STICKY_LOCK:
        _sticky_note(en_q, 1)


def answer_note_pipeline(a_text):
    """翻译 answer → 建蓝便签 → 排列。"""
    en_a = translate_text(a_text)
    if not en_a:
        return
    with STICKY_LOCK:
        _sticky_note(en_a, 2)
        _sticky_arrange()








