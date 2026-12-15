"""Trajtools 包入口。

保持包初始化轻量：导入子模块（如 ``analysis`` / ``trajectory``）时不会连带加载
Qt 视图；只有真正访问 ``TrajExtractWidget`` / ``NeighborStatsDialog`` 时才导入
``Trajtools.view``。这样纯计算模块可以在无图形环境的测试中直接使用。
"""

__all__ = ['TrajExtractWidget', 'NeighborStatsDialog']


def __getattr__(name):
    if name in __all__:
        from Trajtools import view
        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
