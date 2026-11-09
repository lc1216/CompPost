"""守卫：所有文本模式的 ``open()`` 必须显式声明编码。

Windows 的默认文本编码是 GBK，写入 ``Å`` / ``²`` / ``σ`` 这类科学记号会抛
``UnicodeEncodeError``。真实故障：AIMD 导出 "MSD (Å²)" 表头时崩溃
（``'gbk' codec can't encode character '\\xb2'``）。
"""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_PARTS = {"__pycache__", ".git", "tests"}


def _text_opens_without_encoding(source):
    """返回缺少 ``encoding=`` 的文本模式 ``open()`` 行号列表。"""
    tree = ast.parse(source)
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "open":
            continue

        mode = "r"
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            mode = node.args[1].value
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                mode = kw.value.value

        if "b" in str(mode):
            continue                       # 二进制模式不需要编码
        if any(kw.arg == "encoding" for kw in node.keywords):
            continue
        lines.append(node.lineno)
    return lines


def test_scanner_flags_missing_encoding():
    """自检：守卫本身能识别违规写法，避免它形同虚设。"""
    assert _text_opens_without_encoding("open('a.txt', 'w')") == [1]
    assert _text_opens_without_encoding("open('a.txt', 'w', encoding='utf-8')") == []
    assert _text_opens_without_encoding("open('a.bin', 'wb')") == []
    assert _text_opens_without_encoding("open('a.txt', mode='a')") == [1]
    assert _text_opens_without_encoding("open('a.txt')") == [1]


def test_all_text_open_calls_declare_encoding():
    offenders = {}
    for py in sorted(ROOT.rglob("*.py")):
        if any(part in SKIP_PARTS for part in py.parts):
            continue
        if py.name.startswith("_"):
            continue
        source = py.read_text(encoding="utf-8", errors="ignore")
        try:
            lines = _text_opens_without_encoding(source)
        except SyntaxError:
            continue
        if lines:
            offenders[str(py.relative_to(ROOT))] = lines
    assert not offenders, offenders


def test_scientific_headers_are_utf8_safe():
    """导出用到的表头字符在 UTF-8 下必须可往返（GBK 会失败）。"""
    header = "Time_ps\tMSD(Å²)\tσ_NE(S/cm)\tD(cm²/s)\tRg(Å)\n"
    encoded = header.encode("utf-8")
    assert encoded.decode("utf-8") == header

    # 正是这一字符在 GBK 下无法编码，导致真实崩溃
    assert "²".encode("utf-8") == b"\xc2\xb2"
