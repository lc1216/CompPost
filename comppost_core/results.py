"""计算结果负载的字段契约。

背景：各 worker 历史上以裸 ``dict`` 通过信号传递结果，字段名只靠"约定"，
跨模块复用（例如把 AIMD 的扩散张量喂给电导率模块）时无法校验。

本模块为每个结果负载定义 ``dataclass`` 与 ``from_dict()``，提供**可选**的类型化
入口与开发/测试期校验。视图层目前仍以 ``dict`` 消费（全量切换会触及每个视图的
所有取值点，风险较高，留待后续阶段），但新增代码与测试可以直接用这些类型。

用法::

    from comppost_core.results import validate_result, PolyStrainResult

    validate_result("PolyStrain", payload)        # 缺字段即抛 ResultContractError
    typed = PolyStrainResult.from_dict(payload)   # 类型化访问
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any


class ResultContractError(ValueError):
    """结果负载不满足声明的字段契约。"""


def _field_names(cls) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(cls))


def _required_names(cls) -> tuple[str, ...]:
    out = []
    for f in dataclasses.fields(cls):
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            out.append(f.name)
    return tuple(out)


@dataclass(frozen=True)
class _Payload:
    """所有结果负载的基类：按字段声明做严格/宽松取值。"""

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return _field_names(cls)

    @classmethod
    def required_names(cls) -> tuple[str, ...]:
        return _required_names(cls)

    @classmethod
    def from_dict(cls, payload):
        """从 ``dict`` 构造；缺必需字段抛 :class:`ResultContractError`。

        多余字段会被忽略（向前兼容），有默认值的字段缺失时取默认值。
        """
        kwargs = {}
        missing = []
        for f in dataclasses.fields(cls):
            if f.name in payload:
                kwargs[f.name] = payload[f.name]
            elif f.default is not dataclasses.MISSING:
                kwargs[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:
                kwargs[f.name] = f.default_factory()
            else:
                missing.append(f.name)
        if missing:
            raise ResultContractError(
                f"{cls.__name__} 缺少必需字段: {missing}；实际字段: {sorted(payload)}"
            )
        return cls(**kwargs)


def validate_payload(payload, required_fields, label="result"):
    """Generic required-key check for tab-specific result payloads."""
    if not isinstance(payload, dict):
        raise ResultContractError(
            f"{label} 结果必须是 dict，实际为 {type(payload).__name__}")
    missing = [name for name in required_fields if name not in payload]
    if missing:
        raise ResultContractError(
            f"{label} 缺少必需字段: {missing}；实际字段: {sorted(payload)}")
    return payload


@dataclass(frozen=True)
class ChgcarResult(_Payload):
    """ChgcarLoadWorker 的结果（single / diff 两种模式共用）。"""

    mode: str
    structure: Any
    total_grid: Any
    diff_grid: Any
    is_locpot: bool

    # 可选：差分网格积分诊断（AB - A - B）
    diff_diagnostics: Any = None


@dataclass(frozen=True)
class HopTrackResult(_Payload):
    """DynamicHopVoronoiWorker 的结果。"""

    time_ps: Any
    hop_events: Any
    residence_times: Any
    bottleneck_radius_t: Any
    vor_index_timeline: Any
    targetElem: str
    N_tgt: int

    # 可选：PBC 展开诊断与分析参数（见 HopTracktools.worker）
    unwrap_diagnostics: Any = None
    metadata: Any = None


@dataclass(frozen=True)
class PolyStrainResult(_Payload):
    """PolyStrainWorker 的结果。"""

    time_ps: Any
    mean_vol_t: Any
    std_vol_t: Any
    vol_strain_t: Any
    shear_strain_t: Any
    mean_sphericity_t: Any
    mean_baur_t: Any
    vol_time_all: Any
    dist_time_all: Any
    all_dist_flat: Any
    all_vol_flat: Any
    r_corr_dv: float
    slope_dv_dd: float
    site_v0: Any
    freq_cm: Any
    breathing_fft: Any
    targetElem: str
    ligandElem: str
    targetIndices: Any

    # 可选：PBC 展开诊断与分析参数
    unwrap_diagnostics: Any = None
    metadata: Any = None


@dataclass(frozen=True)
class AIMDResult(_Payload):
    """AIMDCalcWorker 的结果。

    ``energies_full`` / ``energies_trunc`` 仅在同时载入能量文件（``hasOut``）
    时出现，故带默认值（可选）。
    """

    time_ps_full: Any
    msd_full: Any
    rmsd_full: Any
    rmsf_full: Any
    rmsf_a_full: Any
    rmsf_b_full: Any
    rmsf_c_full: Any
    msd_a_full: Any
    msd_b_full: Any
    msd_c_full: Any
    rmsd_a_full: Any
    rmsd_b_full: Any
    rmsd_c_full: Any
    msd_col_full: Any

    time_ps_trunc: Any
    msd_trunc: Any
    rmsd_trunc: Any
    rmsf_trunc: Any
    rmsf_a_trunc: Any
    rmsf_b_trunc: Any
    rmsf_c_trunc: Any
    msd_a_trunc: Any
    msd_b_trunc: Any
    msd_c_trunc: Any
    rmsd_a_trunc: Any
    rmsd_b_trunc: Any
    rmsd_c_trunc: Any
    msd_col_trunc: Any

    fit_msd_tot: Any
    fit_msd_a: Any
    fit_msd_b: Any
    fit_msd_c: Any
    fit_msd_col: Any

    D_tot: float
    D_a: float
    D_b: float
    D_c: float
    D_sigma: float
    Haven_Ratio: float

    # 供 Nernst–Einstein 电导率换算
    N_mobile: int
    volume_A3: float

    # 原始总帧数与位移参考原点（*_full 序列可能已被裁到原点之后）
    num_frames_total: int
    origin_idx: int

    D_tensor: Any
    eig_vals: Any
    eig_vecs: Any
    anisotropy_fa: float
    cage_results: Any

    rg_full: Any
    rgx_full: Any
    rgy_full: Any
    rgz_full: Any
    rg_trunc: Any
    rgx_trunc: Any
    rgy_trunc: Any
    rgz_trunc: Any
    pc1_full: Any
    pc2_full: Any
    pc1_trunc: Any
    pc2_trunc: Any

    time_vacf_ps: Any
    vacf: Any
    freq_cm: Any
    vdos: Any
    Alpha: Any
    Visc_cP: Any
    Avg_B: Any
    Avg_Rg: Any

    # 可选字段（仅 hasOut 时存在）
    energies_full: Any = None
    energies_trunc: Any = None

    # 可选字段（msd_mode == "tamsd" 时存在）
    msd_mode: Any = None
    tamsd_time: Any = None
    tamsd_total: Any = None
    tamsd_a: Any = None
    tamsd_b: Any = None
    tamsd_c: Any = None
    tamsd_col: Any = None
    tamsd_fit_tot: Any = None
    tamsd_fit_a: Any = None
    tamsd_fit_b: Any = None
    tamsd_fit_c: Any = None
    tamsd_fit_col: Any = None
    tamsd_full_time: Any = None
    tamsd_full_total: Any = None
    tamsd_full_a: Any = None
    tamsd_full_b: Any = None
    tamsd_full_c: Any = None
    tamsd_full_col: Any = None

    # 可选：PBC 展开诊断（见 comppost_core.pbc.unwrap_trajectory）
    unwrap_diagnostics: Any = None

    # 可选：拟合窗口 / 局部导数 / R² 扫描 / 分块误差（见 AIMDtools.physics）
    fit_diagnostics: Any = None


#: 工具标识 -> 结果类型
RESULT_TYPES = {
    "Chgcar": ChgcarResult,
    "HopTrack": HopTrackResult,
    "PolyStrain": PolyStrainResult,
    "AIMD": AIMDResult,
}

#: 工具标识 -> worker 类名（便于测试把类与契约对上）
WORKER_CLASS_NAMES = {
    "Chgcar": "ChgcarLoadWorker",
    "HopTrack": "DynamicHopVoronoiWorker",
    "PolyStrain": "PolyStrainWorker",
    "AIMD": "AIMDCalcWorker",
}

CHGCAR_RESULT_FIELDS = ChgcarResult.required_names()
HOPTRACK_RESULT_FIELDS = HopTrackResult.required_names()
POLYSTRAIN_RESULT_FIELDS = PolyStrainResult.required_names()
AIMD_RESULT_FIELDS = AIMDResult.required_names()

#: 工具标识 -> 必需字段
RESULT_FIELDS = {key: cls.required_names() for key, cls in RESULT_TYPES.items()}


def validate_result(tool_key: str, payload) -> dict:
    """校验 ``payload`` 是否含该工具的全部必需字段，返回原 payload。

    缺失字段时抛 :class:`ResultContractError`。
    """
    if tool_key not in RESULT_TYPES:
        raise KeyError(f"未知工具标识 {tool_key!r}，可选: {sorted(RESULT_TYPES)}")
    required = RESULT_FIELDS[tool_key]
    missing = [k for k in required if k not in payload]
    if missing:
        raise ResultContractError(
            f"{tool_key} 结果缺少必需字段 {missing}；实际字段: {sorted(payload)}"
        )
    return payload
