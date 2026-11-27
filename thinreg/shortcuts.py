"""User shortcut preferences, independent of registration projects."""
from pathlib import Path
import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence


SHORTCUTS = {
    "save": ("保存项目", "Ctrl+S"),
    "undo": ("撤销项目操作", "Ctrl+Z"),
    "accept_global": ("接受当前帧（全局）", "Ctrl+Return"),
    "previous_frame": ("上一帧", "Left"),
    "next_frame": ("下一帧", "Right"),
    "accept_frame": ("接受当前帧（图像区）", "Return"),
    "toggle_included": ("剔除 / 恢复当前帧", "X"),
    "delete_frames": ("删除所选图像（仅左侧列表）", "Del"),
}
DEFAULT_SHORTCUTS = {key: default for key, (_, default) in SHORTCUTS.items()}


def shortcut_text(sequence: QKeySequence) -> str:
    # Treat main Enter and numeric-keypad Enter as the same user binding.
    text = sequence.toString(QKeySequence.SequenceFormat.PortableText).replace("Enter", "Return")
    return text.replace("Num+", "") if text.endswith("Return") else text


def validate_shortcuts(values: dict) -> dict[str, str]:
    result, used = {}, {}
    for key, (label, _) in SHORTCUTS.items():
        value = values.get(key, DEFAULT_SHORTCUTS[key])
        if not isinstance(value, str):
            raise ValueError(f"{label}的快捷键无效")
        sequence = QKeySequence(value, QKeySequence.SequenceFormat.PortableText)
        if value and (sequence.isEmpty() or sequence.count() != 1 or sequence[0].key() == Qt.Key.Key_unknown):
            raise ValueError(f"{label}请使用单个按键或组合键")
        text = shortcut_text(sequence)
        if text in {"Space", "Esc"}:
            raise ValueError("空格和 Esc 用于图像平移及结束绘制，请选择其他按键")
        if text and text in used:
            raise ValueError(f"“{label}”与“{used[text]}”使用了相同的快捷键")
        result[key] = text
        if text:
            used[text] = label
    return result


def load_shortcuts(root: Path) -> dict[str, str]:
    try:
        values = json.loads((root / ".workbench-shortcuts.json").read_text(encoding="utf-8"))
        if isinstance(values, dict):
            return validate_shortcuts(values)
    except (OSError, ValueError):
        pass
    return DEFAULT_SHORTCUTS.copy()


def save_shortcuts(root: Path, values: dict) -> dict[str, str]:
    values = validate_shortcuts(values)
    target = root / ".workbench-shortcuts.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return values
