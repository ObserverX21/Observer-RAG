"""Observer RAG —— 唯一配置入口。

改参数、改路径、改提示词，都只碰这一个文件（提示词在 prompt.md）。
其它模块一律从这里读，禁止在业务代码里写死数字。
"""

import os
from pathlib import Path

# ============ 路径 ============
# 默认 ~/observerAI；换目录用环境变量 OBSERVER_HOME 指定
BASE_DIR         = Path(os.environ.get("OBSERVER_HOME", Path.home() / "observerAI"))
DB_PATH          = str(BASE_DIR / "real_rag.db")
DF_CACHE_PATH    = str(BASE_DIR / "df_cache.json")
LOG_PATH         = str(BASE_DIR / "chat_stream.log")
BUILD_DF_SCRIPT  = str(BASE_DIR / "build_df_cache.py")

BGE_PATH         = str(BASE_DIR / "models" / "bge-m3")
JINA_PATH        = str(BASE_DIR / "models" / "jina-reranker")
BGE_RERANK_PATH  = str(BASE_DIR / "models" / "bge-reranker")

# ============ 检索 / 重排 ============
W_FTS         = 1.0      # RRF 里 FTS（>=3 字）一路的权重
W_INV         = 1.0      # RRF 里倒排（2 字）一路的权重
W_VEC         = 1.0      # RRF 里向量一路的权重
RRF_K         = 60
RECALL_N      = 30       # 粗筛：每路取多少条，也是候选池上限
TOP_N         = 7        # 最终送给大模型的条数
GUARANTEE_VEC = 3        # 向量头部强制保底进候选
DF_THRESHOLD  = 0.30     # doc_freq 超过这个比例的词直接剔除
USE_RERANK    = True
RERANK_MODEL  = "bge"    # "bge" = CrossEncoder(bge-reranker-v2-m3)
TRUNCATE_N    = 3000     # 送重排前按字符截断，None = 不截断
TRACE         = True     # True = 打印完整检索打分流程
TRACE_COMPACT = True     # True = 每阶段一行、超长自动折行；False = 旧版逐条

# 主题锁定：query 里写 `[主题: xxx]`，先按 source 缩范围再选锚点。
TOPIC_FILTER  = False

# ============ 生成模型 ============
MODEL            = "deepseek-v4-pro"
THINKING         = True
REASONING_EFFORT = "max"      # high / max
MAX_TOKENS       = 64000
HISTORY_CHARS    = 6000       # 历史滑窗上限（字符）

# 网络超时：read 是「两次收包的最大间隔」，不是总时长。
# reasoning_effort=max 时首个 token 之前可能憋十几分钟，所以放得很宽。
LLM_CONNECT_TIMEOUT = 10      # 秒，TCP 握手
LLM_READ_TIMEOUT    = 1200    # 秒，流式静默上限（20 分钟）

# ============ 局域网 API ============
# 令牌从环境变量读，不写进仓库：
#   export OBSERVER_API_TOKEN="你的令牌"
API_PORT  = int(os.environ.get("OBSERVER_API_PORT", "8888"))
API_TOKEN = os.environ.get("OBSERVER_API_TOKEN", "")
MAX_BODY  = 1024 * 1024
JOB_TTL   = 3600              # 已完成任务的保留秒数（pending 永不清理）

# ============ 桌面便签 ============
STICKY_MAX   = 4
STICKY_TIGHT = 323
STICKY_PAD_X = 8
STICKY_PAD_Y = 16
STICKY_H_MAX = 200

# ============ 提示词（external，改人设不用碰代码） ============
PROMPT_PATH = Path(__file__).with_name("prompt.md")
SYSTEM_PROMPT = (
    PROMPT_PATH.read_text(encoding="utf-8").strip()
    if PROMPT_PATH.exists()
    else "你是大鲸鱼。"
)