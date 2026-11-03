# 依赖声明（单一来源）

依赖统一在仓库根目录的 [`pyproject.toml`](../pyproject.toml) 中声明，本文件仅作指针，不再重复列版本号（此前 8 份 `requirements.md` 各自维护，已多次失同步；本文件此前甚至是空的）。

在仓库根目录执行：

```bash
pip install -e .          # 运行依赖
pip install -e ".[test]"  # 含 pytest
```

**本工具的直接依赖**：PyQt6、numpy、scipy、matplotlib
