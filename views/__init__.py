"""
Views package initialization.
"""
from views.view_trajectory import Mod2_TrajExtract
from views.view_freeze_defect import Mod3_Freeze
from views.view_bvel import Mod5_BVEL
from views.view_aimd import Mod6_AIMD
from views.view_pdos import Mod8_PDOS
from views.view_settings import Mod7_Settings
from views.view_hop_track import Mod9_HopTrack
from views.view_poly_strain import Mod10_PolyStrain  # 🌟 导出模块 7

__all__ = [
    'Mod2_TrajExtract',
    'Mod3_Freeze',
    'Mod5_BVEL',
    'Mod6_AIMD',
    'Mod8_PDOS',
    'Mod7_Settings',
    'Mod9_HopTrack',
    'Mod10_PolyStrain'
]