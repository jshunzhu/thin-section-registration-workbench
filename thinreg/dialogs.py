from __future__ import annotations

from dataclasses import asdict
import json
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QHeaderView, QKeySequenceEdit, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .engine import checked_candidate, manual_candidate, project_points
from .model import Frame, Group, Parameters, read_image
from .viewer import ImageView
from .shortcuts import DEFAULT_SHORTCUTS, SHORTCUTS, shortcut_text, validate_shortcuts


class ShortcutSettingsDialog(QDialog):
    def __init__(self, values, parent=None):
        super().__init__(parent)
        self.setWindowTitle("快捷键设置")
        self.setMinimumWidth(480)
        self.values = dict(values)
        layout = QVBoxLayout(self)
        note = QLabel("点击输入框后按下新快捷键；清空可停用。\n切帧和图像区快捷键仅在图像列表或图像区生效；删除仅在左侧图像列表生效。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.editors = {}
        for key, (label, _) in SHORTCUTS.items():
            editor = QKeySequenceEdit(QKeySequence(values[key]))
            editor.setMaximumSequenceLength(1)
            editor.setClearButtonEnabled(True)
            self.editors[key] = editor
            form.addRow(label, editor)
        layout.addLayout(form)
        gestures = QLabel("其他操作（固定）：\nCtrl / Shift：多选图像　Ctrl+A：列表全选\n右键图像：打开操作菜单（可删除所选图像）\n滚轮：缩放　空格 + 拖动 / 中键：平移\n双击：适应窗口　Esc：取消当前绘制")
        gestures.setWordWrap(True)
        layout.addWidget(gestures)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b91c1c;")
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
                                  | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        restore = buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        restore.setText("恢复默认")
        restore.clicked.connect(self.restore_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def restore_defaults(self):
        for key, editor in self.editors.items():
            editor.setKeySequence(QKeySequence(DEFAULT_SHORTCUTS[key]))
        self.error_label.clear()

    def accept(self):
        try:
            self.values = validate_shortcuts({key: shortcut_text(editor.keySequence())
                                             for key, editor in self.editors.items()})
        except ValueError as exc:
            self.error_label.setText(str(exc))
            return
        super().accept()


class AngleDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("序号 → 采集角度")
        layout = QVBoxLayout(self)
        label = QLabel("角度 = 起始角度 +（文件序号 − 起始序号）× 步长\n例如：_2=0°、_3=15°…_8=90°。")
        label.setWordWrap(True)
        layout.addWidget(label)
        form = QFormLayout()
        self.sequence = QSpinBox()
        self.sequence.setRange(-100000, 100000)
        self.sequence.setValue(2)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-36000, 36000)
        self.angle.setSuffix(" °")
        self.step = QDoubleSpinBox()
        self.step.setRange(-360, 360)
        self.step.setValue(15)
        self.step.setSuffix(" °")
        form.addRow("起始序号", self.sequence)
        form.addRow("起始角度", self.angle)
        form.addRow("角度步长", self.step)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return self.sequence.value(), self.angle.value(), self.step.value()


class RecordDialog(QDialog):
    def __init__(self, title, data, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 620)
        layout = QVBoxLayout(self)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(json.dumps(data, ensure_ascii=False, indent=2))
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class ManualPointsDialog(QDialog):
    """All stored coordinates are original pixels, even when the source is displayed aligned."""

    def __init__(self, group: Group, frame: Frame, parameters: Parameters, cache_dir, parent=None):
        super().__init__(parent)
        self.group, self.frame, self.parameters, self.cache_dir = group, frame, parameters, cache_dir
        self.result_candidate = None
        self.pending_source = None
        self.source_image = read_image(frame.path)
        self.target_image = read_image(group.reference.path)
        active = group.candidate(frame)
        self.display_matrix = np.asarray(active.matrix) if active and group.current(active) else np.eye(3)
        self.points = [dict(p) for p in frame.manual_points if p.get("reference_id") == group.reference_id]
        self.setWindowTitle(f"手动对应点 · {frame.name} → {group.reference.name}")
        self.resize(1280, 860)
        layout = QVBoxLayout(self)
        help_label = QLabel("先点左图，再点右图，形成一对。重新拟合至少需要 4 对拟合点；已有方案也可以只添加独立检查点来验证。\n检查点不参与拟合。滚轮缩放，空格/中键平移；坐标始终保存为原图坐标。")
        help_label.setWordWrap(True)
        layout.addWidget(help_label)
        controls = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItem("拟合点", "fit")
        self.kind.addItem("独立检查点", "check")
        self.aligned = QCheckBox("待配准图按当前变换预览")
        self.aligned.setChecked(active is not None and group.current(active))
        self.aligned.toggled.connect(self.refresh_images)
        fit_button = QPushButton("适应窗口")
        fit_button.clicked.connect(lambda: (self.source_view.fit_image(), self.target_view.fit_image()))
        controls.addWidget(QLabel("新点用途"))
        controls.addWidget(self.kind)
        controls.addWidget(self.aligned)
        controls.addStretch()
        controls.addWidget(fit_button)
        layout.addLayout(controls)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.source_view, self.target_view = ImageView(), ImageView()
        self.source_view.set_tool("point")
        self.target_view.set_tool("point")
        for text, view in (("待配准图（左）", self.source_view), ("参考图（右）", self.target_view)):
            container = QWidget()
            box = QVBoxLayout(container)
            box.setContentsMargins(0, 0, 0, 0)
            box.addWidget(QLabel(text))
            box.addWidget(view)
            splitter.addWidget(container)
        layout.addWidget(splitter, 1)
        self.source_view.viewChanged.connect(self.target_view.sync_view)
        self.target_view.viewChanged.connect(self.source_view.sync_view)
        self.source_view.pointClicked.connect(self.source_clicked)
        self.target_view.pointClicked.connect(self.target_clicked)
        self.feedback = QLabel("点击左图开始。")
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["用途", "源 x", "源 y", "参考 x", "参考 y", "变换后误差 px"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(180)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        delete = QPushButton("删除所选点对")
        delete.clicked.connect(self.delete_points)
        reset_pending = QPushButton("取消待配对点")
        reset_pending.clicked.connect(self.reset_pending)
        preview = QPushButton("估计并检查")
        preview.clicked.connect(self.estimate)
        save = QPushButton("生成待检查方案")
        save.setObjectName("primary")
        save.clicked.connect(self.finish)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        for button in (delete, reset_pending, preview):
            actions.addWidget(button)
        actions.addStretch()
        actions.addWidget(cancel)
        actions.addWidget(save)
        layout.addLayout(actions)
        self.refresh_images()
        self.refresh_points()

    def source_clicked(self, x, y):
        point = np.array([[x, y]])
        if self.aligned.isChecked():
            point = project_points(point, np.linalg.inv(self.display_matrix))
        sx, sy = point[0]
        if not (0 <= sx < self.frame.width and 0 <= sy < self.frame.height):
            self.feedback.setText("该位置在源图范围之外，请换一个可见的结构位置。")
            return
        self.pending_source = [float(sx), float(sy)]
        self.feedback.setText(f"已选源点 ({sx:.2f}, {sy:.2f})，请点击右侧参考图。")
        self.refresh_points()

    def target_clicked(self, x, y):
        if self.pending_source is None:
            self.feedback.setText("请先点击左侧待配准图。")
            return
        self.points.append({"source": self.pending_source, "target": [x, y],
                            "kind": self.kind.currentData(), "reference_id": self.group.reference_id})
        self.pending_source, self.result_candidate = None, None
        self.feedback.setText("已添加一对。继续选点，或点击“估计并检查”。")
        self.refresh_points()

    def reset_pending(self):
        self.pending_source = None
        self.refresh_points()

    def refresh_images(self):
        if self.aligned.isChecked():
            source = cv2.warpPerspective(self.source_image, self.display_matrix,
                                          (self.group.reference.width, self.group.reference.height))
        else:
            source = self.source_image
        self.source_view.set_image(source)
        self.target_view.set_image(self.target_image)
        self.refresh_points()

    def refresh_points(self):
        self.source_view.clear_annotations()
        self.target_view.clear_annotations()
        self.table.setRowCount(len(self.points))
        for row, point in enumerate(self.points):
            color = "#c084fc" if point["kind"] == "check" else "#34d399"
            sp = np.array([point["source"]])
            display = project_points(sp, self.display_matrix)[0] if self.aligned.isChecked() else sp[0]
            self.source_view.add_point(*display, row+1, color)
            self.target_view.add_point(*point["target"], row+1, color)
            error = "—"
            if self.result_candidate:
                error = f"{np.linalg.norm(project_points(sp, np.asarray(self.result_candidate.matrix))[0] - point['target']):.3f}"
            values = ["检查" if point["kind"] == "check" else "拟合",
                      *[f"{value:.2f}" for value in point["source"] + point["target"]], error]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
        if self.pending_source:
            point = np.array([self.pending_source])
            display = project_points(point, self.display_matrix)[0] if self.aligned.isChecked() else point[0]
            self.source_view.add_point(*display, "待配对", "#fbbf24")

    def delete_points(self):
        for row in sorted({item.row() for item in self.table.selectedItems()}, reverse=True):
            self.points.pop(row)
        self.result_candidate = None
        self.refresh_points()

    def estimate(self):
        try:
            fits = [p for p in self.points if p.get("kind") == "fit"]
            checks = [p for p in self.points if p.get("kind") == "check"]
            self.result_candidate = (manual_candidate(self.group, self.frame, self.points, self.parameters) if fits
                                     else checked_candidate(self.group, self.frame, checks))
            self.display_matrix = np.asarray(self.result_candidate.matrix)
            self.aligned.setChecked(True)
            quality = self.result_candidate.quality
            residual = quality.get("median_error")
            message = f"原方案未重新拟合。" if self.result_candidate.method == "checked" else f"拟合内点 {quality['inliers']}/{quality['matches']}。"
            if residual is not None:
                message += f"拟合残差中位数 {residual:.3f} px。"
            if "check_mean_error" in quality:
                message += f"独立检查点平均 {quality['check_mean_error']:.3f} px，最大 {quality['check_max_error']:.3f} px。"
            else:
                message += "尚无独立检查点，拟合残差不能替代真实精度验证。"
            self.feedback.setText(message)
            self.refresh_images()
            return True
        except (ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "无法估计", str(exc))
            return False

    def finish(self):
        if self.estimate():
            self.accept()
