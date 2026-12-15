"""Phase 1：共享内核（ComputeWorker + 结果契约）的回归测试。"""
import pathlib
import re

import pytest

from comppost_core.results import (
    RESULT_FIELDS,
    RESULT_TYPES,
    WORKER_CLASS_NAMES,
    AIMDResult,
    PolyStrainResult,
    ResultContractError,
    validate_result,
)
from comppost_core.worker import ComputeWorker


def _worker_class(tool_key):
    """按工具标识导入对应的 worker 类。"""
    from AIMDtools.worker import AIMDCalcWorker
    from Chgcartools.worker import ChgcarLoadWorker
    from HopTracktools.worker import DynamicHopVoronoiWorker
    from PolyStraintools.worker import PolyStrainWorker

    return {
        "Chgcar": ChgcarLoadWorker,
        "HopTrack": DynamicHopVoronoiWorker,
        "PolyStrain": PolyStrainWorker,
        "AIMD": AIMDCalcWorker,
    }[tool_key]


# ---------------------------------------------------------------------------
# 基类契约
# ---------------------------------------------------------------------------
def test_compute_worker_exposes_unified_signals(qapp):
    w = ComputeWorker()
    for name in ("result", "error", "progress"):
        assert hasattr(w, name), name


def test_stop_requests_interruption_on_running_thread(qapp):
    """``stop()`` 应让运行中的线程看到中断请求（协作式取消）。

    注意：``QThread.requestInterruption()`` 在线程未运行时会被 Qt 忽略，
    因此必须用真正运行起来的线程来验证。
    """

    class _Spinner(ComputeWorker):
        def run(self):
            while not self.isInterruptionRequested():
                self.msleep(5)

    w = _Spinner()
    assert not w.isInterruptionRequested()
    w.start()
    try:
        assert not w.isInterruptionRequested()
        w.stop()
        assert w.isInterruptionRequested()
    finally:
        w.stop()
        assert w.wait(5000), "工作线程未在 5s 内退出"


def test_compute_worker_does_not_shadow_qthread_finished():
    # 基类不应把内置的 finished 换成自定义负载信号
    assert "finished" not in ComputeWorker.__dict__


@pytest.mark.parametrize("tool_key", sorted(WORKER_CLASS_NAMES))
def test_every_worker_inherits_compute_worker(tool_key):
    cls = _worker_class(tool_key)
    assert issubclass(cls, ComputeWorker)
    assert cls.__name__ == WORKER_CLASS_NAMES[tool_key]


@pytest.mark.parametrize("tool_key", sorted(WORKER_CLASS_NAMES))
def test_no_worker_redeclares_finished_signal(tool_key):
    """回归守卫：子类重新声明 finished 会遮蔽 QThread 内置信号。"""
    cls = _worker_class(tool_key)
    assert "finished" not in cls.__dict__, (
        f"{cls.__name__} 重新声明了 finished：应继承 ComputeWorker 并 emit result"
    )
    assert "result" in cls.__dict__ or "result" in dir(cls)


def test_no_worker_source_assigns_finished_signal():
    """静态守卫：任何 *worker.py 都不得出现 ``finished = pyqtSignal(...)``。"""
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for py in root.rglob("*worker.py"):
        if "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"^\s*finished\s*=\s*pyqtSignal", text, re.M):
            offenders.append(str(py.relative_to(root)))
    assert not offenders, offenders


# ---------------------------------------------------------------------------
# 结果契约
# ---------------------------------------------------------------------------
def test_result_contracts_cover_every_worker():
    assert set(RESULT_TYPES) == set(WORKER_CLASS_NAMES)
    for key, fields in RESULT_FIELDS.items():
        assert fields, f"{key} 的必需字段为空"


def test_polystrain_result_roundtrip_and_missing_key():
    names = PolyStrainResult.field_names()
    payload = {name: name for name in names}

    typed = PolyStrainResult.from_dict(payload)
    assert typed.targetElem == "targetElem"
    assert typed.site_v0 == "site_v0"

    broken = dict(payload)
    broken.pop("ligandElem")
    with pytest.raises(ResultContractError):
        PolyStrainResult.from_dict(broken)


def test_aimd_result_optional_energy_fields():
    names = AIMDResult.field_names()
    assert "energies_full" in names and "energies_trunc" in names

    payload = {name: 1 for name in names}
    assert AIMDResult.from_dict(payload).energies_full == 1

    payload.pop("energies_full")
    payload.pop("energies_trunc")
    typed = AIMDResult.from_dict(payload)
    assert typed.energies_full is None
    assert typed.energies_trunc is None


def test_validate_result_reports_missing_fields():
    payload = {name: 1 for name in RESULT_FIELDS["PolyStrain"]}
    assert validate_result("PolyStrain", payload) is payload

    payload.pop("freq_cm")
    with pytest.raises(ResultContractError) as exc:
        validate_result("PolyStrain", payload)
    assert "freq_cm" in str(exc.value)


def test_validate_result_rejects_unknown_tool():
    with pytest.raises(KeyError):
        validate_result("NoSuchTool", {})


def test_extra_keys_are_tolerated():
    """向前兼容：负载多出的字段不应导致校验失败。"""
    payload = {name: 1 for name in RESULT_FIELDS["Chgcar"]}
    payload["a_future_field"] = object()
    assert validate_result("Chgcar", payload) is payload


# ---------------------------------------------------------------------------
# 运行时契约执行
# ---------------------------------------------------------------------------
def test_workers_declare_their_result_contract():
    for tool_key in sorted(WORKER_CLASS_NAMES):
        cls = _worker_class(tool_key)
        assert cls.result_contract == tool_key, (cls.__name__, cls.result_contract)


def test_publish_result_enforces_contract(qapp):
    """缺必需字段时 publish_result 必须抛错，而不是把残缺 dict 发出去。"""
    class _W(ComputeWorker):
        result_contract = "PolyStrain"

    w = _W()
    emitted = []
    w.result.connect(lambda payload: emitted.append(payload))

    complete = {name: 1 for name in RESULT_FIELDS["PolyStrain"]}
    w.publish_result(complete)
    assert emitted == [complete]

    incomplete = dict(complete)
    incomplete.pop("freq_cm")
    with pytest.raises(ResultContractError):
        w.publish_result(incomplete)
    # 校验失败的那次不应再发射结果
    assert len(emitted) == 1


def test_publish_result_without_contract_just_emits(qapp):
    w = ComputeWorker()
    emitted = []
    w.result.connect(lambda payload: emitted.append(payload))
    w.publish_result({"anything": 1})
    assert emitted == [{"anything": 1}]
