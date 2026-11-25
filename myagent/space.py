"""
知识库空间（Space）

为什么需要它：
知识库原来是"一个大池子"，所有文档的切片混在一起检索。实测问题很直接——
问"系统架构分为哪几层"（开题报告里的），会召回生产报告里同样含"系统""层"
的段落，因为向量相似度分不开项目背景。文档越多，同词干扰越严重。

解决办法不是把阈值调高（那会让正确答案也一起被踢掉），而是入库时就打上
"这段属于哪个项目"的标签，检索时先按标签筛，再算相似度。

实现上刻意选了 metadata 过滤而不是"一个空间一个 collection"：
- collection 数量会随项目数增长，每个都占一份索引，删项目还得删库
- Chroma 的 where 过滤走的是同一份索引的倒排，成本低
- 统计、改名、迁移都在一张表里做，不用遍历库

三个概念要分清：
- 空间名（space）：用户看得见的分组，例如「开题报告」「生产数据」
- 当前空间（current）：界面上选中的那个，后续对话默认只查它
- 全库（None）：显式要求跨空间检索时才用，不给默认值
"""

from __future__ import annotations

import contextvars
import re

# 未指定空间时的归属。老数据（加这个功能之前入库的）全部落到这里，
# 保证"升级后原来的东西还查得到"，不需要用户重新入库。
DEFAULT_SPACE = "default"
DEFAULT_LABEL = "通用"

# 模型可以传这几个词表示"不限定空间"
_ALL_MARKERS = {"all", "*", "全部", "全库", "不限"}

# 当前空间的默认值刻意是 "all"（全库）而不是 default。
# 原因：没有界面上下文的入口（CLI、脚本、第三方直接调 search）本来就没有
# "用户选中的空间"这回事，让它们默认全库，升级前后的检索结果才一致。
# 一旦退化成 default，这些调用会全部查空 —— 看起来就像数据丢了。
_current: contextvars.ContextVar[str] = contextvars.ContextVar(
    "xy_space", default="all"
)

MAX_LEN = 40


def normalize(name: str | None) -> str:
    """把用户/模型给的空间名整理成可入库的形式。

    Chroma 的 metadata 值可以是任意字符串，但空间名会出现在界面上、
    也会出现在工具返回里，所以统一：去首尾空白、折叠内部空白、
    去掉控制字符、限长。空值一律当作默认空间。
    """
    s = (name or "").strip()
    if not s:
        return DEFAULT_SPACE
    s = re.sub(r"\s+", " ", s)
    s = "".join(ch for ch in s if ch.isprintable())
    return s[:MAX_LEN] or DEFAULT_SPACE


def is_all(name: str | None) -> bool:
    """是否表示"不限空间"（全库检索）。"""
    return (name or "").strip().lower() in _ALL_MARKERS


def resolve(requested: str | None) -> str | None:
    """把一次检索请求的 space 参数解析成实际过滤值。

    返回 None 表示不过滤（全库）。这是唯一允许返回 None 的地方，
    其它地方一律返回具体空间名——避免"None 到底是没指定还是全库"的歧义。
    """
    if is_all(requested):
        return None
    if requested is None or not str(requested).strip():
        return current()
    return normalize(requested)


def label(name: str) -> str:
    """给界面/提示用的显示名。"""
    return DEFAULT_LABEL if name == DEFAULT_SPACE else name


# ---------- 当前空间（跟着请求走，不是进程全局） ----------

def set_current(name: str | None) -> contextvars.Token:
    """设置本次请求的当前空间，返回 token（在 finally 里 reset）。

    用 contextvars 而不是模块级变量，原因和 origin.py 一样：
    网页里用户选了「开题报告」，同时外部 API 打进来问「生产数据」，
    两者互不干扰。模块级变量会被对方的赋值改掉。
    """
    return _current.set(normalize(name))


def reset_current(token: contextvars.Token) -> None:
    try:
        _current.reset(token)
    except Exception:
        pass


def current() -> str:
    return _current.get()
