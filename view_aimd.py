"""
外观模式接口：接驳主程序的调用，
实际业务逻辑已完全下沉并解耦至 `aimd/` 包内。
"""

# 直接从子包的 mod_main 中导出 Mod6_AIMD 供 main_app.py 调用
from aimd.mod_main import Mod6_AIMD

__all__ = ['Mod6_AIMD']