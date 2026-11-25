"""把已有的 31 段按来源分派到三个空间（一次性迁移）。

为什么要这一步：
加空间功能之前入库的片段没有 space 字段，启动时统一补成了 default。
补完只是"不丢"，不会自动按项目分开——那需要一个来源到空间的映射。
这个脚本就是那份映射，跑一次即可，重复跑是幂等的（已有的不会重复搬）。

用法：
  .venv/Scripts/python.exe .workbuddy/migrate_to_spaces.py          # 执行
  .venv/Scripts/python.exe .workbuddy/migrate_to_spaces.py --dry    # 只看计划
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myagent import bootstrap  # noqa: E402

# 来源文件名 → 目标空间。键要和入库时的 source 完全一致（就是文件名）
PLAN = {
    "Agent搭建方法论.md": "方法论",
    "LLHAT_10-11月_项目开题报告_正文稿.docx": "开题报告",
    "01_生产报告.txt": "生产数据",
}


def main() -> int:
    dry = "--dry" in sys.argv
    bootstrap.load_env_config()
    rag = bootstrap.build_rag()

    before = {(s["name"], s["chunks"]) for s in rag.spaces()}
    print("迁移前：")
    for name, chunks in sorted(before):
        print(f"  {name}: {chunks} 段")

    total = 0
    for source, space in PLAN.items():
        n = rag.move_source(source, space) if not dry else 0
        # dry 模式下没法预知条数，直接查一下当前归属
        if dry:
            hits = rag.files.get(where={"source": source}, include=["metadatas"])
            n = len(hits.get("ids") or [])
        total += n
        print(f"{'[计划]' if dry else '[执行]'} {source} → {space}: {n} 段")

    print(f"\n{'计划移动' if dry else '实际移动'} {total} 段")

    if not dry:
        print("\n迁移后：")
        for s in rag.spaces():
            print(f"  {s['label']}（{s['name']}）: {s['chunks']} 段 / {s['sources']} 个文件")
            for f in s["files"]:
                print(f"    · {f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
