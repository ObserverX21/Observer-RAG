"""主题锁定 —— 默认关闭，`config.TOPIC_FILTER = True` 时启用。

语法：query 里带 `[主题: xxx]`，xxx 按子串匹配 `chunks.source`（房间号/月份标签）。

设计意图（原注释保留）：
  主题是观测者手打的、全系统里唯一可靠的人工先验。filter 与 rank 必须分离：
  先用 source 做召回**前**的符号约束，再在这个子集里用向量选一个锚点，
  硬插到候选池第一位。交给重排去裁决，等于把标注权让给统计噪声。

放在独立文件里，是为了主检索流程（search.retrieve）在关闭时一行都不碰它。
"""

import re

import numpy as np

_PATTERN = re.compile(r"\[主题:\s*([^\]]+)\]")


def parse(query):
    """拆出 (去掉标记的 query, topic 或 None)。"""
    m = _PATTERN.search(query)
    if not m:
        return query, None
    topic = m.group(1).strip()
    return query.replace(m.group(0), "").strip(), topic


def anchor(cur, qvec, topic):
    """在 source LIKE %topic% 的子集里，找与 qvec 点积最大的块；无则 None。

    入库向量已归一化，点积即余弦相似度。
    """
    sub_ids = [r[0] for r in cur.execute(
        "SELECT id FROM chunks WHERE source LIKE ?", (f"%{topic}%",))]
    if not sub_ids:
        return None

    placeholders = ",".join("?" * len(sub_ids))
    rows = list(cur.execute(
        f"SELECT chunk_id, embedding FROM vec_chunks WHERE chunk_id IN ({placeholders})",
        sub_ids))
    if not rows:
        return None

    ids = [r[0] for r in rows]
    matrix = np.array([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    scores = np.dot(matrix, qvec)
    return ids[int(np.argmax(scores))]
