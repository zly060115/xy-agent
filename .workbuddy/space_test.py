"""知识库空间（space）功能的回归测试。

在临时目录里跑，不碰 ~/.xy 的真实数据。

覆盖：
  1. space 模块的归一化与三态解析
  2. 入库/检索按空间隔离（同名文件不互相覆盖）
  3. 老数据补 space 字段的迁移
  4. 改名 / 删除 / 挪来源
  5. 工具层（search_knowledge / list_spaces / ingest_local_file）的 space 参数
  6. 会话池按请求传空间

用法：.venv/Scripts/python.exe .workbuddy/space_test.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASS.append(name)
        print(f"  ✓ {name}")
    else:
        FAIL.append(f"{name} {detail}".strip())
        print(f"  ✗ {name}  {detail}")


def section(title: str) -> None:
    print(f"\n{title}")


# 假的 embed：按字符哈希造固定维度向量，不依赖 Ollama。
# 只要同一段文本每次得到同一个向量，检索的距离关系就稳定。
def fake_embed(texts: list[str]) -> list[list[float]]:
    import hashlib

    out = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        vec = [b / 255.0 for b in h[:16]]
        # 归一化，让余弦距离落在合理区间
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        out.append([x / norm for x in vec])
    return out


def main() -> int:
    from myagent import space as space_mod
    from myagent.rag import RAGStore

    tmp = Path(tempfile.mkdtemp(prefix="xy_space_test_"))
    try:
        # ---------- 1. space 模块 ----------
        section("1. space 模块")
        check("空值归到默认空间", space_mod.normalize("") == "default")
        check("去首尾空白", space_mod.normalize("  开题报告  ") == "开题报告")
        check("折叠内部空白", space_mod.normalize("a  b") == "a b")
        check("超长截断", len(space_mod.normalize("x" * 100)) == space_mod.MAX_LEN)
        check("all 识别为全库", space_mod.is_all("all") and space_mod.is_all("*"))
        check("中文全库标记", space_mod.is_all("全部"))
        check("普通名字不算全库", not space_mod.is_all("开题报告"))
        check("resolve(all) 返回 None", space_mod.resolve("all") is None)

        tok = space_mod.set_current("方法论")
        check("set_current 生效", space_mod.current() == "方法论")
        check("resolve(None) 取当前空间", space_mod.resolve(None) == "方法论")
        check("resolve(具体名) 覆盖当前", space_mod.resolve("开题报告") == "开题报告")
        space_mod.reset_current(tok)
        check("reset 后回到默认的全库态", space_mod.current() == "all")

        check("默认空间显示名是通用", space_mod.label("default") == "通用")
        check("自定义空间原样显示", space_mod.label("开题报告") == "开题报告")

        # ---------- 2. 入库与检索隔离 ----------
        section("2. 入库与检索隔离")
        store = RAGStore(tmp / "db", embed_fn=fake_embed)

        text_a = "苹果项目的系统架构分为应用层、核心层、数据层。苹果项目采用 PySide6。"
        text_b = "香蕉项目的系统架构分为接入层、调度层。香蕉项目采用 Electron。"

        store.add_file_chunks("/x/a.md", [text_a], source_name="报告.md", space="苹果项目")
        store.add_file_chunks("/x/b.md", [text_b], source_name="报告.md", space="香蕉项目")

        check("两空间各 1 段", store.files.count() == 2, f"实际 {store.files.count()}")
        spaces = {s["name"]: s for s in store.spaces()}
        check("列出两个空间", set(spaces) == {"苹果项目", "香蕉项目"}, str(list(spaces)))
        check("同名来源不互相覆盖", all(s["sources"] == 1 for s in spaces.values()))

        only_a = store.search("系统架构", top_k=5, space="苹果项目")
        check("限定空间只返回该空间", all(h["space"] == "苹果项目" for h in only_a), str(only_a))
        check("限定空间命中正确的文档", "PySide6" in (only_a[0]["text"] if only_a else ""))

        only_b = store.search("系统架构", top_k=5, space="香蕉项目")
        check("另一个空间也只返回自己", all(h["space"] == "香蕉项目" for h in only_b))

        both = store.search("系统架构", top_k=5, space="all")
        check("all 跨空间返回两条", len(both) == 2, f"实际 {len(both)}")
        check("all 结果带 space 字段", {h["space"] for h in both} == {"苹果项目", "香蕉项目"})

        # 三态：不传 = 当前空间
        tok = space_mod.set_current("苹果项目")
        implicit = store.search("系统架构", top_k=5)
        space_mod.reset_current(tok)
        check("不传 space 时跟随当前空间", all(h["space"] == "苹果项目" for h in implicit))

        # 记忆库不受空间影响
        store.memory.add(ids=["m1"], documents=["苹果项目以前聊过"], embeddings=fake_embed(["苹果项目以前聊过"]))
        mem = store.search("苹果项目", top_k=3, collection="memory")
        check("记忆库检索不受空间过滤影响", len(mem) == 1, f"实际 {len(mem)}")

        # ---------- 3. 老数据迁移 ----------
        section("3. 老数据补 space 字段")
        # 绕开 add_file_chunks，直接写一条没有 space 的旧格式记录
        store.files.add(
            ids=["legacy::0"],
            documents=["这是一条加空间功能之前入库的老数据"],
            metadatas=[{"source": "老文件.txt", "path": "/x/老文件.txt", "chunk_index": 0}],
            embeddings=fake_embed(["这是一条加空间功能之前入库的老数据"]),
        )
        check("迁移前按空间查不到老数据", store.search("老数据", top_k=5, space="default") == [])

        fixed = store.migrate_spaces()
        check("migrate_spaces 补了 1 条", fixed == 1, f"实际 {fixed}")
        check("再跑一次是幂等的", store.migrate_spaces() == 0)

        legacy = store.search("老数据", top_k=5, space="default")
        check("迁移后能按默认空间查到", len(legacy) == 1, f"实际 {len(legacy)}")

        # ---------- 4. 改名 / 删除 / 挪来源 ----------
        section("4. 改名 / 删除 / 挪来源")
        moved = store.rename_space("香蕉项目", "香蕉项目V2")
        check("改名搬了 1 段", moved == 1, f"实际 {moved}")
        names = {s["name"] for s in store.spaces()}
        check("旧名消失、新名出现", "香蕉项目" not in names and "香蕉项目V2" in names, str(names))
        hit = store.search("Electron", top_k=3, space="香蕉项目V2")
        check("改名后仍能检索到", len(hit) == 1 and "Electron" in hit[0]["text"])

        try:
            store.rename_space("default", "别的名字")
            check("默认空间不允许改名", False)
        except ValueError:
            check("默认空间不允许改名", True)

        n = store.move_source("老文件.txt", "归档")
        check("挪来源搬了 1 段", n == 1, f"实际 {n}")
        check(
            "挪来源后在新空间可查",
            len(store.search("老数据", top_k=3, space="归档")) == 1,
        )
        check("move_source 重复调用不再搬", store.move_source("老文件.txt", "归档") == 0)

        deleted = store.delete_space("香蕉项目V2")
        check("删除空间清了 1 段", deleted == 1, f"实际 {deleted}")
        check("删除后空间列表里没有它", "香蕉项目V2" not in {s["name"] for s in store.spaces()})

        st = store.stats()
        check("stats 带 space_count", st.get("space_count") == len(store.spaces()), str(st))
        check("stats 的 spaces 是名字→段数", isinstance(st.get("spaces"), dict))

        # ---------- 5. 工具层 ----------
        section("5. 工具层")
        from myagent import runtime
        from myagent.runtime import set_runtime
        from myagent.tools import TOOLS, execute_tool

        set_runtime(rag=store)
        check("search_knowledge 注册了 space 参数",
              "space" in TOOLS["search_knowledge"]["spec"]["parameters"]["properties"])
        check("ingest_local_file 注册了 space 参数",
              "space" in TOOLS["ingest_local_file"]["spec"]["parameters"]["properties"])
        check("list_spaces 工具已注册", "list_spaces" in TOOLS)

        tok = space_mod.set_current("苹果项目")
        out = execute_tool("search_knowledge", {"query": "系统架构"})
        space_mod.reset_current(tok)
        check("工具默认查当前空间", "苹果项目" in out and "PySide6" in out, out[:80])

        out_all = execute_tool("search_knowledge", {"query": "系统架构", "space": "all"})
        check("工具传 all 时不限空间", "全库" in out_all, out_all[:80])

        # 指定一个不存在的空间：必然查空，这时应当提示"还有别的空间"
        out_none = execute_tool("search_knowledge", {"query": "系统架构", "space": "空空间"})
        check("查不到时提示还有别的空间",
              "没有检索到" in out_none and "其他空间" in out_none, out_none[:120])

        listing = execute_tool("list_spaces", {})
        check("list_spaces 列出空间名", "苹果项目" in listing, listing[:80])
        check("list_spaces 标出当前空间", "当前" in listing)

        # ---------- 6. 会话池传空间 ----------
        section("6. 会话池按请求传空间")
        from myagent.sessions import AgentPool

        seen: list[str] = []

        class FakeAgent:
            def run(self, text, on_step=None):
                seen.append(space_mod.current())
                return "ok"

        pool = AgentPool(lambda: FakeAgent(), max_sessions=4)
        pool.run("s1", "你好", space="苹果项目")
        pool.run("s1", "再来", space="香蕉项目")
        pool.run("s2", "默认")
        check("逐轮空间生效且互不影响", seen[:2] == ["苹果项目", "香蕉项目"], str(seen[:2]))
        check("不传空间时保持全库态", seen[2] == "all", str(seen[2]))

        # 线程池里 contextvars 不自动继承，但 sessions.run 是同一线程内设置的，
        # 这里再确认跑完一次之后当前空间被复原（不污染后续调用）
        outside = space_mod.current()
        check("调用结束后空间已复原", outside == "all", outside)

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 56)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for f in FAIL:
        print(f"  ✗ {f}")
    print("=" * 56)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
