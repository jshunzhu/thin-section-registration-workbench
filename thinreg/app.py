from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from functools import wraps
from pathlib import Path
from threading import Event
import argparse
import copy
import os
import sys
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QEvent, QItemSelectionModel, QSize, Qt, QThreadPool, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter,
    QSizePolicy, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QToolButton, QVBoxLayout, QWidget,
)

from .dialogs import AngleDialog, ManualPointsDialog, RecordDialog, ShortcutSettingsDialog
from .engine import (Cancelled, RegistrationEngine, common_region, export_group, manual_candidate,
                     nudge_candidate, preprocess_image, project_points, warp_image)
from .model import (Candidate, Frame, Group, Parameters, Project, STATUS_LABELS, file_hash,
                    read_image, uid)
from .viewer import ComparisonWidget, pixmap_from_bgr
from .workers import Task
from .smart import SmartOptions, SmartRegistrationEngine
from .shortcuts import load_shortcuts, save_shortcuts, shortcut_text
from .layout import AdaptiveRow, ColumnSplitter, FrameList
from .preferences import WorkspacePreferences


STYLE = """
QMainWindow, QDialog { background: #f1f5f9; }
QWidget { font-family: 'Microsoft YaHei UI', 'Segoe UI'; font-size: 10pt; color: #233044; }
QToolBar { background: #ffffff; border-bottom: 1px solid #dce3ed; spacing: 7px; padding: 6px; }
QPushButton { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 5px; padding: 6px 9px; }
QPushButton:hover { border-color: #3b82f6; background: #eff6ff; }
QPushButton:disabled { color: #94a3b8; background: #f1f5f9; }
QPushButton#primary, QPushButton#exportButton { color: white; background: #2563eb; border: 1px solid #2563eb; }
QPushButton#primary:hover, QPushButton#exportButton:hover { background: #1d4ed8; }
QPushButton#primary:disabled, QPushButton#exportButton:disabled { background: #94a3b8; border-color: #94a3b8; }
QGroupBox { font-weight: 600; border: 1px solid #d6deea; border-radius: 6px; margin-top: 13px; padding: 10px 8px 7px; background: #ffffff; }
QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 4px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { min-height: 25px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 3px; padding: 1px 4px; }
QSpinBox:disabled, QDoubleSpinBox:disabled { color: #94a3b8; background: #f1f5f9; border-color: #e2e8f0; }
QLabel:disabled, QCheckBox:disabled { color: #94a3b8; }
QListWidget, QTableWidget, QPlainTextEdit { background: #ffffff; border: 1px solid #d6deea; selection-background-color: #dbeafe; selection-color: #172554; }
QListWidget::item { border-bottom: 1px solid #edf2f7; padding: 5px; }
QListWidget::item:selected { background: #dbeafe; color: #172554; }
QHeaderView::section { background: #e8eef6; color: #334155; padding: 5px; border: none; border-right: 1px solid #d6deea; }
QLabel#banner { background: #e0edff; color: #1e40af; padding: 8px; border-radius: 5px; }
QLabel#quality { background: #f8fafc; padding: 6px; border: 1px solid #e2e8f0; border-radius: 4px; }
QFrame#viewPanel, QFrame#preparationSection { background: #ffffff; border: 1px solid #d6deea; border-radius: 6px; }
QLabel#sectionTitle { font-weight: 600; color: #172554; }
QLabel#hint { color: #52647b; }
QTabWidget::pane { border: 1px solid #d6deea; background: #f8fafc; }
QTabBar::tab { padding: 7px 10px; }
QTabBar::tab:selected { color: #1d4ed8; background: #ffffff; }
QSplitter#workspaceSplitter::handle:horizontal { background: #dbe4ef; border-left: 2px solid #f1f5f9; border-right: 2px solid #f1f5f9; }
QSplitter#workspaceSplitter::handle:horizontal:hover { background: #60a5fa; }
QStatusBar { background: #ffffff; }
"""


def workspace_root() -> Path:
    if os.environ.get("THINREG_WORKSPACE"):
        return Path(os.environ["THINREG_WORKSPACE"]).resolve()
    if getattr(sys, "frozen", False):
        location = Path(sys.executable).resolve().parent
        for directory in [location, *list(location.parents)[:3]]:
            if (directory / "Dataset").is_dir():
                return directory
        return location
    return Path(__file__).resolve().parents[1]


def guarded(function):
    @wraps(function)
    def wrapper(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except Exception as exc:
            self.report_error(str(exc), traceback.format_exc())
            if hasattr(self, "lock_checkbox") and self.frame:
                self.lock_checkbox.blockSignals(True)
                self.lock_checkbox.setChecked(self.frame.locked)
                self.lock_checkbox.blockSignals(False)
            return None
    return wrapper


def button(text, callback, primary=False):
    control = QPushButton(text)
    control.clicked.connect(callback)
    if primary:
        control.setObjectName("primary")
    return control


def explanation(text):
    label = QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


def workflow_section(parent_layout, title, description):
    card = QFrame()
    card.setObjectName("preparationSection")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(9, 9, 9, 9)
    heading = QLabel(title)
    heading.setObjectName("sectionTitle")
    layout.addWidget(heading)
    if description:
        layout.addWidget(explanation(description))
    parent_layout.addWidget(card)
    return layout


class MainWindow(QMainWindow):
    def __init__(self, root: str | Path | None = None):
        super().__init__()
        # Qt's offscreen platform has no system font database on Windows. Load local fonts for QA rendering.
        if os.name == "nt" and not QFontDatabase.families():
            font_root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for font in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
                path = font_root / font
                if path.exists():
                    QFontDatabase.addApplicationFont(str(path))
        self.root = Path(root or workspace_root())
        self.preferences = WorkspacePreferences(self.root)
        self.shortcuts = load_shortcuts(self.root)
        self.project: Project | None = None
        self.group_id = self.frame_id = self.preview_candidate_id = None
        self.revision = 0
        self.undo_stack = []
        self.image_cache = {}
        self.region = None
        self.refreshing = False
        self.jobs = {}
        self.latest_jobs = {}
        self.close_requested = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.setWindowTitle("薄片配准工作台 · 智能配准")
        resource_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
        self.setWindowIcon(QIcon(str(resource_root / "assets" / "workbench.svg")))
        self.resize(1540, 1000)
        self.setMinimumSize(1060, 680)
        if QApplication.platformName() == "windows" and QApplication.primaryScreen():
            area = QApplication.primaryScreen().availableGeometry()
            self.resize(min(1540, max(1060, area.width()-50)), min(1000, max(680, area.height()-70)))
        self.setStyleSheet(STYLE)
        self.build_ui()
        self.common_timer = QTimer(self)
        self.common_timer.setSingleShot(True)
        self.common_timer.setInterval(180)
        self.common_timer.timeout.connect(self.compute_common)
        self.source_timer = QTimer(self)
        self.source_timer.setSingleShot(True)
        self.source_timer.setInterval(600)
        self.source_timer.timeout.connect(self.sources_changed)
        self.parameter_timer = QTimer(self)
        self.parameter_timer.setSingleShot(True)
        self.parameter_timer.setInterval(250)
        self.parameter_timer.timeout.connect(self.persist_parameters)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(lambda _: self.source_timer.start())
        self.watcher.directoryChanged.connect(lambda _: self.source_timer.start())
        self.refresh_all()

    @property
    def group(self):
        if self.project:
            return next((g for g in self.project.groups if g.id == self.group_id), None)
        return None

    @property
    def frame(self):
        return next((f for f in self.group.frames if f.id == self.frame_id), None) if self.group else None

    @property
    def candidate(self):
        if not self.group or not self.frame:
            return None
        return next((c for c in self.group.candidates if c.id == self.preview_candidate_id
                     and c.frame_id == self.frame_id), None) or self.group.candidate(self.frame)

    @property
    def exporting(self):
        return any(job["kind"] == "export" for job in self.jobs.values())

    def build_ui(self):
        toolbar = QToolBar("导航")
        toolbar.setObjectName("mainNavigation")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)
        self.action_new = toolbar.addAction("新建项目", self.new_project)
        self.action_open = toolbar.addAction("打开项目", self.open_project)
        toolbar.addSeparator()
        toolbar.addAction("导入图像", self.import_images)
        toolbar.addAction("导入文件夹", self.import_folder)
        self.action_save = toolbar.addAction("保存", self.save_project)
        self.action_undo = toolbar.addAction("撤销", self.undo)
        toolbar.addSeparator()
        project_menu = QMenu("项目管理", self)
        project_menu.addAction("重命名当前组", self.rename_group)
        project_menu.addAction("移动所选帧到其他组", self.move_frames)
        project_menu.addAction("重新定位 / 更新当前源图", self.relocate_frame)
        project_menu.addSeparator()
        project_menu.addAction("打开项目目录", lambda: self.open_directory(self.project.directory if self.project else ""))
        project_menu.addAction("检查源文件", self.sources_changed)
        project_menu.addAction("设置输出目录", self.choose_output)
        project_button = QToolButton()
        project_button.setText("项目管理")
        project_button.setMenu(project_menu)
        project_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        toolbar.addWidget(project_button)
        toolbar.addAction("快捷键设置", self.show_shortcut_settings)
        toolbar.addAction("使用说明", self.show_help)
        self.action_accept = QAction("接受当前帧", self)
        self.action_accept.triggered.connect(self.accept_frame)
        self.addAction(self.action_accept)
        self.apply_shortcuts()
        self.status_text = QLabel("就绪")
        self.statusBar().addWidget(self.status_text, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(150)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.cancel_button = button("取消计算", self.cancel_jobs)
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.cancel_button)
        outer = QWidget()
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(10, 8, 10, 8)
        self.banner = QLabel("新建或打开项目，然后导入图像开始配准。")
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        outer_layout.addWidget(self.banner)
        horizontal = self.column_splitter = ColumnSplitter()
        # Left: groups and frames.
        left = QWidget()
        left.setMinimumWidth(170)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 3, 0)
        self.group_combo = QComboBox()
        self.group_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.group_combo.setMinimumContentsLength(7)
        self.group_combo.setObjectName("groupSelector")
        self.group_combo.currentIndexChanged.connect(self.group_changed)
        left_layout.addWidget(self.group_combo)
        self.frame_list = FrameList()
        self.frame_list.setObjectName("frameList")
        self.frame_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.frame_list.setToolTip("Ctrl / Shift 多选，Ctrl+A 全选；按 Delete 或右键删除所选图像。仅从项目移除，原始文件保留。")
        self.frame_list.setIconSize(QSize(66, 52))
        self.frame_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.frame_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.frame_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.frame_list.currentItemChanged.connect(self.frame_changed)
        self.frame_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.frame_list.customContextMenuRequested.connect(self.frame_menu)
        self.frame_list.installEventFilter(self)
        left_layout.addWidget(self.frame_list, 1)
        left_layout.addWidget(AdaptiveRow(button("设为参考", self.set_reference), button("修改角度", self.edit_angle)))
        left_layout.addWidget(AdaptiveRow(button("剔除 / 恢复", self.toggle_included), button("映射整组角度", self.remap_angles)))
        horizontal.addWidget(left)
        # Middle: viewer and history.
        middle = QWidget()
        middle.setMinimumWidth(300)
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(3, 0, 3, 0)
        view_panel = self.visualization_panel = QFrame()
        view_panel.setObjectName("viewPanel")
        view_layout = QVBoxLayout(view_panel)
        view_layout.setContentsMargins(9, 7, 9, 7)
        view_layout.setSpacing(5)
        self.view_mode = QComboBox()
        self.view_mode.setObjectName("viewMode")
        for label, mode in [("透明叠加", "overlay"), ("并排对比（同步缩放）", "side"), ("交替闪烁", "flash"),
                            ("棋盘格对比", "checker"), ("边界对比", "edge"), ("当前原图", "source"), ("参考图", "reference")]:
            self.view_mode.addItem(label, mode)
        self.view_mode.setAccessibleName("可视化方式")
        self.view_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.view_mode.setMinimumContentsLength(7)
        self.view_mode.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.view_mode.currentIndexChanged.connect(self.view_mode_changed)
        view_layout.addWidget(QLabel("可视化方式"))
        view_layout.addWidget(AdaptiveRow(self.view_mode, button("适应窗口", self.fit_previews)))
        self.view_hint = explanation("")
        view_layout.addWidget(self.view_hint)
        display_options = QHBoxLayout()
        self.opacity_label = QLabel("当前图占比")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setAccessibleName("透明叠加时当前图的占比")
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setMaximumWidth(130)
        self.opacity.setToolTip("0% 只看参考图，100% 只看当前图；仅在透明叠加时可调。")
        self.opacity.valueChanged.connect(self.opacity_changed)
        self.opacity_value = QLabel("50%")
        self.opacity_value.setMinimumWidth(self.opacity_value.fontMetrics().horizontalAdvance("100%"))
        self.mask_checkbox = QCheckBox("仅看公共区域")
        self.mask_checkbox.setToolTip("只显示整组保留图像都覆盖的区域，其余位置显示为黑色。未全部验收时为暂定交集；不修改原图。")
        self.mask_checkbox.toggled.connect(self.refresh_image)
        self.matches_checkbox = QCheckBox("显示匹配点")
        self.matches_checkbox.setToolTip("显示用于配准的对应点和连线，辅助检查匹配位置；不代表独立精度验证。")
        self.matches_checkbox.toggled.connect(self.refresh_image)
        display_options.addWidget(self.opacity_label)
        display_options.addWidget(self.opacity, 1)
        display_options.addWidget(self.opacity_value)
        display_options.addStretch()
        view_layout.addLayout(display_options)
        view_layout.addWidget(AdaptiveRow(self.mask_checkbox, self.matches_checkbox))
        left_layout.addWidget(view_panel)
        vertical = QSplitter(Qt.Orientation.Vertical)
        self.comparison = ComparisonWidget()
        self.comparison.left.regionCreated.connect(self.region_created)
        self.comparison.left.installEventFilter(self)
        self.comparison.right.installEventFilter(self)
        vertical.addWidget(self.comparison)
        history_box = QWidget()
        history_layout = QVBoxLayout(history_box)
        history_layout.setContentsMargins(0, 2, 0, 0)
        history_head = QHBoxLayout()
        history_head.addWidget(explanation("试验方案 · 点击预览，在“检查”中采用"), 1)
        history_head.addStretch()
        history_head.addWidget(button("详细记录", self.show_record))
        history_layout.addLayout(history_head)
        self.history = QTableWidget(0, 6)
        self.history.setObjectName("candidateHistory")
        self.history.setHorizontalHeaderLabels(["结果预览", "方案", "配对路径", "内点", "残差 px", "分布覆盖"])
        self.history.setIconSize(QSize(96, 64))
        self.history.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.history.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.history.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.history.itemSelectionChanged.connect(self.history_selected)
        history_layout.addWidget(self.history)
        vertical.addWidget(history_box)
        vertical.setSizes([580, 220])
        middle_layout.addWidget(vertical, 1)
        horizontal.addWidget(middle)
        # Each workflow page scrolls independently; tabs and frame details stay visible.
        settings = QWidget()
        settings.setMinimumWidth(280)
        controls = QVBoxLayout(settings)
        controls.setContentsMargins(3, 0, 0, 0)
        self.frame_info = QLabel("尚未选择图像")
        self.frame_info.setWordWrap(True)
        self.frame_info.setObjectName("quality")
        controls.addWidget(self.frame_info)
        preparation = QWidget()
        prep = QVBoxLayout(preparation)
        prep.setContentsMargins(8, 10, 8, 10)
        prep.setSpacing(10)
        title = QLabel("图像准备")
        title.setObjectName("sectionTitle")
        prep.addWidget(title)
        prep.addWidget(explanation("以下设置均为可选；图像清晰且没有干扰时，可直接进入“试配”。"))

        crop_layout = workflow_section(prep, "裁剪范围", "只在框内匹配；框外不参与最终公共区域。点击“画裁剪框”后，在图上拖出矩形。")
        crop_layout.addWidget(AdaptiveRow(button("画裁剪框", lambda: self.set_tool("crop")),
                                         button("数值裁剪", self.numeric_crop), button("清除裁剪", self.clear_crop)))
        self.crop_info = explanation("当前：保留完整原图")
        crop_layout.addWidget(self.crop_info)
        ignore_layout = workflow_section(prep, "忽略干扰区域", "圈出比例尺、文字等干扰，只排除这些位置的匹配点，导出仍保留原内容。")
        ignore_layout.addWidget(AdaptiveRow(button("忽略矩形", lambda: self.set_tool("ignore_rect")),
                                           button("忽略多边形", lambda: self.set_tool("ignore_polygon"))))
        self.region_info = QLabel("当前：0 个忽略区")
        self.region_info.setWordWrap(True)
        ignore_layout.addWidget(self.region_info)
        ignore_layout.addWidget(AdaptiveRow(button("删除最后忽略区", self.remove_ignore), button("清空忽略区", self.clear_ignores)))
        ignore_layout.addWidget(explanation("矩形：拖动绘制。多边形：依次点击，右键或双击结束；Esc 取消。"))
        prep.addWidget(button("将区域设置应用整组", self.apply_regions_group))
        enhancement_layout = workflow_section(prep, "图像增强", "暗图可尝试提亮，对比度低可尝试局部增强。仅用于匹配，导出保留原图颜色和亮度。")
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.enhancement = QComboBox()
        for label, value in [("不增强（原始灰度）", "gray"), ("提亮暗图（Gamma）", "gamma"), ("增强局部对比（CLAHE）", "clahe")]:
            self.enhancement.addItem(label, value)
        self.gamma = self.float_spin(.1, 3., .7, .1)
        self.clahe = self.float_spin(.1, 20., 2., .5)
        form.addRow("增强方式", self.enhancement)
        form.addRow("提亮参数（<1 更亮）", self.gamma)
        form.addRow("局部对比强度", self.clahe)
        self.enhancement.currentIndexChanged.connect(self.enhancement_mode_changed)
        self.enhancement_mode_changed()
        enhancement_layout.addLayout(form)
        enhancement_layout.addWidget(AdaptiveRow(button("应用当前帧增强", lambda: self.apply_enhancement(False)),
                                                 button("应用整组增强", lambda: self.apply_enhancement(True))))
        self.enhancement_preview = QCheckBox("预览已应用的增强")
        self.enhancement_preview.setToolTip("先点击应用，再勾选预览；自动切换到当前原图，显示匹配所用的灰度图。")
        self.enhancement_preview.toggled.connect(self.preview_enhancement)
        enhancement_layout.addWidget(self.enhancement_preview)
        enhancement_layout.addWidget(explanation("调整后先点击应用，再勾选预览查看效果。"))
        trial = QWidget()
        trial_layout = QVBoxLayout(trial)
        trial_layout.setSpacing(10)
        trial_layout.addWidget(explanation("先选少量图像试配，检查满意后，再用相同设置处理整组。Ctrl / Shift 可多选。"))
        matching = workflow_section(trial_layout, "匹配方式", "首次使用可保留默认设置；暗图或角度变化较大时，可开启辅助比较。")
        self.auto_enhance = QCheckBox("自动比较图像增强")
        self.auto_enhance.setToolTip("分别尝试原始灰度、Gamma 提亮和 CLAHE 局部对比度增强，保留不同方案供比较。")
        self.auto_bridge = QCheckBox("自动比较中间帧路径")
        self.auto_bridge.setChecked(True)
        matching.addWidget(self.auto_enhance)
        matching.addWidget(self.auto_bridge)
        matching.addWidget(explanation("中间帧：借助其他角度的图像，分步对齐到参考图。"))
        self.max_bridge_frames = QSpinBox()
        self.max_bridge_frames.setRange(1, 2147483647)
        self.max_bridge_frames.setValue(2)
        self.max_bridge_frames.setFixedWidth(84)
        self.max_bridge_frames.setEnabled(self.auto_bridge.isChecked())
        self.auto_bridge.toggled.connect(self.max_bridge_frames.setEnabled)
        bridge_form = QFormLayout()
        bridge_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        bridge_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        bridge_form.addRow("中间帧上限（张）", self.max_bridge_frames)
        matching.addLayout(bridge_form)
        bridge_note = QLabel("优先连接拍摄角度相近的图像。10° 间隔可先尝试 4–6 张；上限只限制每条路径的中间帧数。")
        bridge_note.setWordWrap(True)
        matching.addWidget(bridge_note)
        parameter_layout = workflow_section(trial_layout, "参数方案", "通常使用标准参数即可；自定义设置可保存后重复使用。")
        self.advanced_toggle = QCheckBox("调整高级参数（可选）")
        self.advanced = QWidget()
        advanced_form = QFormLayout(self.advanced)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.model_combo = QComboBox()
        for label, value in [("相似变换（默认）", "similarity"), ("仿射变换", "affine"), ("透视 / 单应矩阵", "homography")]:
            self.model_combo.addItem(label, value)
        self.nfeatures = QSpinBox()
        self.nfeatures.setRange(100, 50000)
        self.nfeatures.setSingleStep(500)
        self.nfeatures.setValue(4000)
        self.contrast = self.float_spin(.001, 1., .04, .005, 3)
        self.edge = self.float_spin(1., 100., 10., 1.)
        self.sigma = self.float_spin(.1, 5., 1.6, .1)
        self.ratio = self.float_spin(.1, .99, .75, .05)
        self.ransac = self.float_spin(.1, 20., 3., .25)
        for label, widget in [("几何模型", self.model_combo), ("特征数上限", self.nfeatures),
                              ("对比度阈值", self.contrast), ("边缘阈值", self.edge), ("Sigma", self.sigma),
                              ("匹配比值", self.ratio), ("RANSAC / 原图 px", self.ransac)]:
            advanced_form.addRow(label, widget)
        self.advanced.hide()
        self.advanced_toggle.toggled.connect(self.advanced.setVisible)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("标准参数", None)
        self.preset_combo.activated.connect(self.load_preset)
        parameter_layout.addWidget(AdaptiveRow(self.preset_combo, button("保存参数方案", self.save_preset)))
        parameter_layout.addWidget(self.advanced_toggle)
        parameter_layout.addWidget(self.advanced)
        run_layout = workflow_section(trial_layout, "开始试配", "设置只用于下一次计算；已锁定的图像会自动跳过。")
        self.smart_selected_button = button("智能配准所选帧", lambda: self.start_registration(False, smart=True), True)
        self.smart_group_button = button("智能处理本组", lambda: self.start_registration(True, smart=True))
        run_layout.addWidget(button("试配所选帧", lambda: self.start_registration(False), True))
        run_layout.addWidget(button("处理整组未锁定帧", lambda: self.start_registration(True)))
        self.trial_status = explanation("尚未开始试配")
        run_layout.addWidget(self.trial_status)
        smart_card = QFrame()
        smart_card.setObjectName("preparationSection")
        smart_layout = QVBoxLayout(smart_card)
        smart_layout.setContentsMargins(9, 9, 9, 9)
        smart_title = QLabel("智能配准")
        smart_title.setObjectName("sectionTitle")
        smart_layout.addWidget(smart_title)
        smart_layout.addWidget(explanation("常规匹配困难时，自动比较增强、缩放特征与结构补救。结果需检查后接受。"))
        smart_layout.addWidget(AdaptiveRow(self.smart_selected_button, self.smart_group_button))
        self.smart_status = explanation("选择困难图像，或处理本组未锁定帧。")
        smart_layout.addWidget(self.smart_status)
        trial_layout.addWidget(smart_card)
        self.smart_options_toggle = QCheckBox("智能补救设置（可选）")
        self.smart_options_panel = QWidget()
        smart_form = QFormLayout(self.smart_options_panel)
        smart_form.setContentsMargins(0, 0, 0, 0)
        smart_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.smart_search_radius = QSpinBox()
        self.smart_search_radius.setRange(8, 400)
        self.smart_search_radius.setValue(40)
        self.smart_search_radius.setSuffix(" px")
        self.smart_search_radius.setToolTip("结构块在初始结果附近搜索的原图像素范围；适合同视野、小位移的 PPL/XPL。大角度先依赖特征或中间帧。")
        self.smart_ignore_annotation = QCheckBox("匹配时忽略右下角标注")
        self.smart_ignore_annotation.setChecked(True)
        self.smart_ignore_annotation.setToolTip("仅用于智能匹配：忽略右下角宽 18%、高 16% 的区域；仍尊重已设置的裁剪及忽略区。导出保留原内容。")
        smart_form.addRow("结构搜索范围", self.smart_search_radius)
        smart_form.addRow(self.smart_ignore_annotation)
        smart_layout.addWidget(self.smart_options_toggle)
        smart_layout.addWidget(self.smart_options_panel)
        self.smart_options_panel.hide()
        self.smart_options_toggle.toggled.connect(self.smart_options_panel.setVisible)
        self.smart_search_radius.valueChanged.connect(self.smart_options_edited)
        self.smart_ignore_annotation.toggled.connect(self.smart_options_edited)
        inspection = QWidget()
        inspect_layout = QVBoxLayout(inspection)
        inspect_layout.setSpacing(10)
        review_layout = workflow_section(inspect_layout, "检查并确认", "放大观察裂隙、晶界等结构；可用叠加或闪烁检查是否对齐。")
        self.inspection_summary = explanation("选择图像后，查看配准结果。")
        review_layout.addWidget(self.inspection_summary)
        review_layout.addWidget(button("采用正在浏览的方案", self.use_candidate))
        review_layout.addWidget(AdaptiveRow(button("接受当前帧", self.accept_frame, True), button("标记问题", self.mark_problem)))
        self.lock_checkbox = QCheckBox("锁定当前结果")
        self.lock_checkbox.setToolTip("接受后自动锁定；整组处理会跳过锁定图像。如需重新计算，请先取消锁定。")
        self.lock_checkbox.toggled.connect(self.lock_changed)
        review_layout.addWidget(self.lock_checkbox)
        self.accept_all_button = button("一键接受本组当前结果", self.accept_all_frames)
        self.accept_all_button.setToolTip("保留已锁定结果，接受其余图像当前采用的方案（默认推荐）；仅浏览的历史方案不会被采用。\n已剔除、已标记问题、过期或无有效结果的图像会跳过；可撤销本次操作。")
        review_layout.addWidget(self.accept_all_button)
        review_layout.addWidget(explanation("先手动锁定需要指定方案的图像，再一键接受其余图像的当前采用结果；已锁定结果保持不变。"))
        self.accept_all_hint = explanation("")
        review_layout.addWidget(self.accept_all_hint)
        self.quality_toggle = QCheckBox("查看计算指标（辅助判断）")
        review_layout.addWidget(self.quality_toggle)
        self.quality = QLabel("计算后显示质量指标。")
        self.quality.setObjectName("quality")
        self.quality.setWordWrap(True)
        self.quality.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.quality.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        review_layout.addWidget(self.quality)
        self.quality.hide()
        self.quality_toggle.toggled.connect(self.quality.setVisible)
        nudge_layout = workflow_section(inspect_layout, "位置微调（可选）", "仍有少量偏移时，以当前采用结果为起点，输入调整量，再生成新方案。")
        self.dx = self.float_spin(-100, 100, 0, .25)
        self.dy = self.float_spin(-100, 100, 0, .25)
        self.rotation = self.float_spin(-10, 10, 0, .05, 3)
        nudge_form = QFormLayout()
        nudge_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for label, spin, hint in (("水平移动（像素）", self.dx, "正数向右，负数向左。例如 1 表示向右移动 1 个原图像素。"),
                                  ("垂直移动（像素）", self.dy, "正数向下，负数向上。例如 -1 表示向上移动 1 个原图像素。"),
                                  ("旋转（度）", self.rotation, "正数逆时针，负数顺时针；围绕参考图有效范围的中心旋转。")):
            spin.setAccessibleName(label)
            spin.setToolTip(hint)
            nudge_form.addRow(label, spin)
        nudge_layout.addLayout(nudge_form)
        nudge_layout.addWidget(explanation("水平：正数向右，负数向左。\n垂直：正数向下，负数向上。\n旋转：正数逆时针，负数顺时针。"))
        nudge_layout.addWidget(button("生成并预览微调方案", self.nudge))
        nudge_layout.addWidget(explanation("单位按原图计算；生成后需要重新检查并接受。"))
        manual_layout = workflow_section(inspect_layout, "手动选点（可选）", "自动对齐不理想时，在两张图中标出同一位置重新配准；也可仅添加独立检查点，测量已有结果。")
        manual_layout.addWidget(button("打开手动选点工具", self.manual_points))
        export_box = QWidget()
        export_layout = QVBoxLayout(export_box)
        export_layout.setSpacing(10)
        common_layout = workflow_section(export_layout, "确认导出范围", "公共区域是整组保留图像都覆盖的部分；导出时，其余位置填黑。")
        self.common_info = QLabel("尚无可用公共区域。")
        self.common_info.setWordWrap(True)
        common_layout.addWidget(self.common_info)
        common_layout.addWidget(button("在中间预览公共区域", self.preview_common_region))
        output_layout = workflow_section(export_layout, "保存位置", "每次导出新建一个版本文件夹，保存 PNG 图像、掩膜和配准记录。")
        self.output_info = explanation("尚未设置输出目录")
        self.output_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        output_layout.addWidget(self.output_info)
        output_layout.addWidget(button("选择输出目录", self.choose_output))
        publish_layout = workflow_section(export_layout, "导出图像", "先在“检查”页逐帧接受或一键接受本组当前结果；参考图无需再次接受。")
        self.export_hint = explanation("")
        publish_layout.addWidget(self.export_hint)
        self.export_button = button("导出已验收图像组", self.start_export, True)
        self.export_button.setObjectName("exportButton")
        publish_layout.addWidget(self.export_button)
        self.open_export_button = button("打开最近导出", self.open_last_export)
        publish_layout.addWidget(self.open_export_button)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("workflowTabs")
        self.workflow_scrolls = []
        for pane, title in ((preparation, "准备"), (trial, "试配"), (inspection, "检查"), (export_box, "导出")):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(pane)
            self.workflow_scrolls.append(scroll)
            self.settings_tabs.addTab(scroll, title)
        self.settings_tabs.setTabToolTip(0, "可选：设置裁剪、忽略区和匹配增强")
        self.settings_tabs.setTabToolTip(1, "计算并比较配准方案")
        self.settings_tabs.setTabToolTip(2, "检查对齐效果，逐帧或整组验收")
        self.settings_tabs.setTabToolTip(3, "查看公共区域，导出已验收的图像")
        controls.addWidget(self.settings_tabs, 1)
        self.settings_tabs.currentChanged.connect(self.workflow_tab_changed)
        for layout in (prep, trial_layout, inspect_layout, export_layout):
            layout.addStretch()
        for label in settings.findChildren(QLabel):
            if label.wordWrap():
                label.setMinimumWidth(0)
                label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        horizontal.addWidget(settings)
        horizontal.setSizes([240, 930, 345])
        horizontal.setStretchFactor(1, 1)
        self.resize_preview_timer = QTimer(self)
        self.resize_preview_timer.setSingleShot(True)
        self.resize_preview_timer.setInterval(60)
        self.resize_preview_timer.timeout.connect(self.fit_previews)
        horizontal.splitterMoved.connect(lambda *_: self.resize_preview_timer.start())
        outer_layout.addWidget(horizontal, 1)
        self.setCentralWidget(outer)
        for widget in (self.nfeatures, self.contrast, self.edge, self.sigma, self.ratio, self.ransac,
                       self.max_bridge_frames):
            widget.valueChanged.connect(self.parameters_edited)
        self.model_combo.currentIndexChanged.connect(self.parameters_edited)
        self.auto_enhance.toggled.connect(self.parameters_edited)
        self.auto_bridge.toggled.connect(self.parameters_edited)
        self.view_mode_changed()

    @staticmethod
    def float_spin(low, high, value, step, decimals=2):
        widget = QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setDecimals(decimals)
        widget.setSingleStep(step)
        widget.setValue(value)
        return widget

    def fit_previews(self):
        self.frame_list.doItemsLayout()
        self.comparison.left.fit_image()
        if self.comparison.right_container.isVisible():
            self.comparison.right.fit_image()

    def preview_common_region(self, *_):
        self.view_mode.setCurrentIndex(self.view_mode.findData("overlay"))
        self.mask_checkbox.setChecked(True)
        self.refresh_image()

    def message(self, text):
        self.status_text.setText(text)
        self.status_text.setToolTip(text)

    def report_error(self, text, details=""):
        self.message(text.splitlines()[0] if text else "发生错误")
        if self.project and details:
            log_dir = self.project.root / "logs"
            log_dir.mkdir(exist_ok=True)
            with open(log_dir / "events.log", "a", encoding="utf-8") as log:
                log.write(f"\n{datetime.now().isoformat()}\n{details}\n")
        QMessageBox.warning(self, "操作未完成", text)

    def require_frame(self):
        if not self.frame:
            raise ValueError("请先导入并选择图像")

    def change(self):
        if not self.project:
            raise ValueError("请先新建或打开项目")
        if self.exporting:
            raise ValueError("正在导出本次验收快照；可继续查看图像，取消或完成导出后再编辑")
        self.undo_stack.append(self.project.to_dict())
        self.undo_stack = self.undo_stack[-30:]
        self.revision += 1

    def commit(self, text="已自动保存"):
        self.save_project()
        self.refresh_all()
        self.message(text)

    @guarded
    def save_project(self, *_):
        if self.project:
            self.project.save()
            self.message("项目已保存 · " + self.project.directory)

    @guarded
    def undo(self, *_):
        if not self.undo_stack or not self.project:
            self.message("没有可撤销的项目操作")
            return
        if self.exporting:
            raise ValueError("导出期间不能撤销，请先取消或完成导出")
        self.project = Project.from_dict(self.undo_stack.pop(), self.project.directory)
        self.revision += 1
        self.project.verify_sources()
        self.watch_sources()
        self.commit("已撤销；磁盘上的导出版本和原图均保留")

    def load_project_object(self, project: Project):
        if self.exporting:
            raise ValueError("请先完成或取消当前导出")
        self.cancel_jobs()
        self.project = project
        self.revision += 1
        self.undo_stack, self.image_cache, self.region = [], {}, None
        self.group_id = project.groups[0].id if project.groups else None
        self.frame_id = self.preview_candidate_id = None
        self.trial_status.setText("尚未开始试配")
        self.smart_status.setText("选择困难图像，或处理本组未锁定帧。")
        self.watch_sources()
        self.refresh_all()
        self.preferences.remember_project(project.directory)
        if project.groups:
            self.message("项目已打开；原图按内容哈希验证，未自动接受任何配准结果")
        else:
            self.message("空项目已打开，可直接导入图像或文件夹 · " + project.directory)

    @guarded
    def new_project(self, *_):
        if self.exporting:
            raise ValueError("请先完成或取消当前导出")
        default_root = self.root / "Projects"
        default_root.mkdir(exist_ok=True)
        default = Path(self.preferences.directory("projects", default_root)) / ("Project_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".irproj")
        name, _ = QFileDialog.getSaveFileName(self, "新建项目目录", str(default), "配准项目 (*.irproj)")
        if not name:
            return False
        directory = Path(name)
        self.preferences.remember_directory("projects", directory.parent)
        if directory.suffix.lower() != ".irproj":
            directory = directory.with_name(directory.name + ".irproj")
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("请选择新的空项目目录；已有项目请使用“打开项目”")
        project = Project(name=directory.stem, export_root=str(self.root / "Dataset" / "Registered"))
        project.save(directory)
        self.load_project_object(project)
        return True

    @guarded
    def open_project(self, *_):
        name = QFileDialog.getExistingDirectory(self, "打开项目目录（选择 .irproj 文件夹）",
                                                self.preferences.directory("projects", self.root / "Projects"))
        if name:
            self.preferences.remember_directory("projects", Path(name).parent)
            self.open_project_path(name)

    def open_project_path(self, path):
        if self.exporting:
            raise ValueError("请先完成或取消当前导出")
        directory = Path(path).resolve()
        if directory.is_dir() and not (directory / "project.json").exists():
            if directory.suffix.lower() != ".irproj" or any(directory.iterdir()):
                raise ValueError("该目录没有 project.json；请选择已有项目，或空的 .irproj 项目文件夹")
            project = Project(name=directory.stem, export_root=str(self.root / "Dataset" / "Registered"))
            project.save(directory)
        else:
            project = Project.load(directory)
        self.load_project_object(project)

    @guarded
    def import_images(self, *_):
        if self.project is None and not self.new_project():
            return
        names, _ = QFileDialog.getOpenFileNames(self, "选择同一视野的图像", self.image_directory(),
                                               "8 位图像 (*.jpg *.jpeg *.png)")
        if names:
            self.preferences.remember_directory("images", Path(names[0]).parent)
            self.import_paths(names)

    @guarded
    def import_folder(self, *_):
        if self.project is None and not self.new_project():
            return
        name = QFileDialog.getExistingDirectory(self, "选择原图文件夹（包括子目录）", self.image_directory())
        if name:
            self.preferences.remember_directory("images", name)
            paths = [str(p) for p in Path(name).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file()]
            if not paths:
                raise ValueError("文件夹中没有 JPG / PNG 图像")
            self.import_paths(paths)

    def image_directory(self):
        default = Path(self.frame.path).parent if self.frame else self.root / "Dataset" / "Origin"
        return self.preferences.directory("images", default)

    def import_paths(self, paths):
        if self.exporting:
            raise ValueError("请先完成或取消导出")
        dialog = AngleDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        snapshot = Project.from_dict(self.project.to_dict(), self.project.directory)
        def work(cancel, progress):
            progress(f"导入并验证 {len(paths)} 张图像…")
            count, errors = snapshot.import_files(paths, *values)
            if cancel.is_set():
                raise Cancelled()
            return snapshot, count, errors
        def done(result):
            project, count, errors = result
            self.change()
            self.project = project
            self.watch_sources()
            self.commit(f"已导入 {count} 张图像；重复路径已跳过")
            if errors:
                self.report_error("部分图像未导入：\n" + "\n".join(errors))
        self.start_job("import", work, done)

    def selected_ids(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.frame_list.selectedItems()]

    def path_label(self, path):
        names = {f.id: f.name for g in self.project.groups for f in g.frames} if self.project else {}
        return " → ".join(names.get(fid, "历史帧 " + fid[:6]) for fid in path)

    def path_angles(self, path):
        frames = {f.id: f for g in self.project.groups for f in g.frames} if self.project else {}
        return " → ".join(f"{frames[fid].angle:g}°" if fid in frames else "历史帧" for fid in path)

    def get_image(self, frame):
        if frame.source_error:
            raise ValueError(f"{frame.name}：{frame.source_error}")
        stat = Path(frame.path).stat()
        key = (frame.path, stat.st_mtime_ns, stat.st_size)
        if key not in self.image_cache:
            self.image_cache[key] = read_image(frame.path)
            if len(self.image_cache) > 24:
                self.image_cache.pop(next(iter(self.image_cache)))
        return self.image_cache[key]

    def refresh_all(self):
        self.refreshing = True
        output = self.project.export_root if self.project else ""
        self.output_info.setText(output or "尚未设置输出目录")
        has_export = bool(self.project and any(run.get("group_id") == self.group_id for run in self.project.exports))
        self.open_export_button.setEnabled(has_export)
        self.open_export_button.setToolTip("打开当前组最近一次导出的文件夹" if has_export else "当前组完成首次导出后可用")
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        if self.project:
            for group in self.project.groups:
                self.group_combo.addItem(f"{group.name} · {len(group.frames)} 张", group.id)
            index = self.group_combo.findData(self.group_id)
            if index < 0 and self.project.groups:
                index = 0
            self.group_combo.setCurrentIndex(index)
            self.group_id = self.group_combo.currentData()
            self.setWindowTitle(f"{self.project.name} · 薄片配准工作台")
            self.banner.setText(f"{self.project.name}  |  先试配 → 比较方案 → 整组处理 → 检查验收 → 公共区域导出   ·   所有编辑自动保存，可在顶部撤销")
        else:
            self.group_id = None
        self.group_combo.blockSignals(False)
        selected = set(self.selected_ids())
        current = self.frame_id
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        if self.group:
            for frame in self.group.frames:
                status = "已剔除" if not frame.included else STATUS_LABELS.get(frame.status, frame.status)
                if frame.source_error:
                    status = "源图异常"
                item = QListWidgetItem(f"{frame.name}\n{frame.angle:g}°  ·  {status}")
                item.setData(Qt.ItemDataRole.UserRole, frame.id)
                item.setToolTip(frame.path + "\n" + (frame.note or frame.source_error))
                try:
                    image = self.get_image(frame)
                    scale = min(66 / frame.width, 52 / frame.height)
                    thumb = cv2.resize(image, (max(1, round(frame.width*scale)), max(1, round(frame.height*scale))))
                    item.setIcon(QIcon(pixmap_from_bgr(thumb)))
                except (ValueError, OSError):
                    item.setForeground(QColor("#b91c1c"))
                if not frame.included:
                    item.setForeground(QColor("#94a3b8"))
                elif frame.status == "accepted":
                    item.setForeground(QColor("#047857"))
                elif frame.status in {"failed", "stale", "problem"}:
                    item.setForeground(QColor("#b45309"))
                self.frame_list.addItem(item)
            ids = [f.id for f in self.group.frames]
            row = ids.index(current) if current in ids else 0
            self.frame_list.setCurrentRow(row)
            self.frame_id = self.frame_list.currentItem().data(Qt.ItemDataRole.UserRole) if ids else None
            if selected.intersection(ids):
                for i in range(self.frame_list.count()):
                    item = self.frame_list.item(i)
                    item.setSelected(item.data(Qt.ItemDataRole.UserRole) in selected)
            self.set_parameters(self.group.parameters)
            smart_options = SmartOptions(**self.group.smart_options)
            self.smart_search_radius.setValue(smart_options.search_radius)
            self.smart_ignore_annotation.setChecked(smart_options.ignore_annotation)
        else:
            self.frame_id = self.preview_candidate_id = None
        self.frame_list.blockSignals(False)
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("标准参数", None)
        if self.project:
            for name in self.project.presets:
                self.preset_combo.addItem(name, name)
        self.preset_combo.blockSignals(False)
        self.refreshing = False
        self.refresh_frame()
        self.update_accept_all()
        if hasattr(self, "common_timer"):
            self.request_common()

    def group_changed(self, *_):
        if self.refreshing:
            return
        self.group_id = self.group_combo.currentData()
        self.frame_id = self.preview_candidate_id = None
        self.region = None
        self.refresh_all()

    def frame_changed(self, current, previous):
        if self.refreshing:
            return
        self.frame_id = current.data(Qt.ItemDataRole.UserRole) if current else None
        self.preview_candidate_id = None
        self.refresh_frame()

    def refresh_frame(self):
        frame = self.frame
        self.lock_checkbox.blockSignals(True)
        if not frame:
            self.frame_info.setText("尚未选择图像")
            self.inspection_summary.setText("导入图像后，先到“试配”页计算配准方案。")
            self.quality.setText("导入图像后，先选择参考帧和少量待配准帧进行试配。")
            self.lock_checkbox.setChecked(False)
            self.lock_checkbox.setEnabled(False)
            self.history.setRowCount(0)
            self.comparison.left.set_image(np.full((480, 640, 3), (44, 32, 26), np.uint8))
            self.comparison.left_label.setText("导入图像 / 导入文件夹，开始第一组配准" if self.project
                                               else "新建项目 / 打开项目，开始第一组配准")
            self.comparison.timer.stop()
        else:
            status = STATUS_LABELS.get(frame.status, frame.status) if frame.included else "已剔除，不参与导出"
            self.frame_info.setText(f"{frame.name} · {status}\n{frame.width} × {frame.height}  ·  {frame.angle:g}°\n参考：{self.group.reference.name}")
            crop = "完整原图" if frame.crop is None else str(frame.roi()) + " (x, y, w, h)"
            self.crop_info.setText(f"当前：{crop}")
            self.region_info.setText(f"当前：{len(frame.ignores)} 个忽略区")
            self.enhancement.setCurrentIndex(max(0, self.enhancement.findData(frame.enhancement)))
            self.gamma.setValue(frame.gamma)
            self.clahe.setValue(frame.clahe_clip)
            self.lock_checkbox.setEnabled(frame.id != self.group.reference_id)
            self.lock_checkbox.setChecked(frame.locked)
            self.refresh_history()
            self.refresh_quality()
            self.refresh_image()
        self.lock_checkbox.blockSignals(False)

    def refresh_history(self):
        self.history.blockSignals(True)
        choices = [c for c in self.group.candidates if c.frame_id == self.frame_id]
        self.history.setRowCount(len(choices))
        current = self.candidate
        for row, candidate in enumerate(reversed(choices)):
            quality = candidate.quality
            variant_names = {"configured": "按帧设置", "gray": "原始灰度", "gamma": "Gamma", "clahe": "CLAHE", "manual": "手动点",
                             "smart_structure": "梯度结构块", "ngf_structural_patch": "梯度结构块"}
            variant = "/".join(dict.fromkeys(variant_names.get(e.get("variant", ""), e.get("variant", "")) for e in candidate.edges))
            method = {"sift": "SIFT", "manual": "手动拟合", "nudge": "人工微调", "checked": "检查点验证",
                      "smart_proxy_sift": "智能·缩放特征", "smart_rootsift": "智能·RootSIFT",
                      "smart_structure": "智能·结构匹配", "ngf_patch_similarity": "结构补配"}.get(candidate.method, candidate.method)
            title = ("● 当前采用 " if candidate.id == self.frame.active_candidate else "") + method + " · " + variant
            if not self.group.current(candidate):
                title += " [历史/过期]"
            values = ["", title, self.path_angles(candidate.path), str(quality.get("inliers", "—")),
                      self.number(quality.get("median_error")), f"{quality.get('coverage', 0):.0%}"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, candidate.id)
                item.setToolTip(title + "\n" + self.path_label(candidate.path))
                if column == 0 and candidate.thumbnail and self.project:
                    path = self.project.root / candidate.thumbnail
                    if path.exists():
                        item.setIcon(QIcon(str(path)))
                self.history.setItem(row, column, item)
            self.history.setRowHeight(row, 66)
            if current and candidate.id == current.id:
                self.history.selectRow(row)
        self.history.blockSignals(False)
        QTimer.singleShot(0, self.scroll_history_current)

    def scroll_history_current(self):
        index = self.history.currentIndex()
        if index.isValid():
            self.history.scrollTo(index, QTableWidget.ScrollHint.PositionAtCenter)

    def history_selected(self):
        if self.refreshing or not self.history.selectedItems():
            return
        self.preview_candidate_id = self.history.selectedItems()[0].data(Qt.ItemDataRole.UserRole)
        self.refresh_quality()
        self.refresh_image()

    @staticmethod
    def number(value, decimals=3):
        return "—" if value is None else f"{value:.{decimals}f}"

    def refresh_quality(self):
        candidate = self.candidate
        if not self.frame:
            return
        if self.frame.id == self.group.reference_id:
            self.inspection_summary.setText("这是参考图，其他图像以它为基准对齐，无需再次接受。")
            self.quality.setText("参考图不需要移动。\n裁剪决定最终输出画布；忽略区只影响匹配。")
            return
        if candidate is None:
            self.inspection_summary.setText("尚无配准方案，请先到“试配”页计算。")
            self.quality.setText(self.frame.note or "尚无方案。选择当前帧或多选几张后，点击“试配所选帧”。")
            return
        quality = candidate.quality
        multi_hop = quality.get("hops", 1) > 1
        prefix = "当前采用方案" if candidate.id == self.frame.active_candidate else "正在浏览历史方案（未采用）"
        if not self.group.current(candidate) or self.frame.status == "stale":
            prefix += "\n需要复核，不能直接导出"
        self.inspection_summary.setText(prefix + ("\n满意后先点击“采用正在浏览的方案”，再接受当前帧。"
                                                 if candidate.id != self.frame.active_candidate else
                                                 "\n已接受并锁定。" if self.frame.status == "accepted" and self.frame.locked else
                                                 "\n请对比图像，确认对齐后接受当前帧。"))
        text = (f"{prefix}\n"
                f"{'拟合结构块' if candidate.method == 'smart_structure' else '内点'} {quality.get('inliers', '—')} / 匹配 {quality.get('matches', '—')}\n"
                f"内点比例 {quality.get('inlier_ratio', 0):.1%} · 分布覆盖 {quality.get('coverage', 0):.1%}\n"
                f"{'最差配对残差' if multi_hop else '拟合残差'}：中位 {self.number(quality.get('median_error'))} px\n"
                f"P95 {self.number(quality.get('p95_error'))} px · 有效覆盖 {quality.get('valid_coverage', 0):.1%}\n"
                f"{quality.get('cross_validation', '未独立验证')}")
        if "check_mean_error" in quality:
            text += f"\n独立检查：平均 {quality['check_mean_error']:.3f} / 最大 {quality['check_max_error']:.3f} px"
        if quality.get("smart_stage"):
            text += "\n智能方法：" + {"standard": "常规匹配", "structure": "梯度结构块匹配"}.get(quality["smart_stage"], quality["smart_stage"])
        if quality.get("smart_status") == "review":
            text += "\n智能补救未证实一致性，当前为常规候选，请重点检查。"
        structural = quality.get("structural_consistency")
        if structural:
            text += (f"\n保留结构块检查 P95：{self.number(structural.get('heldout_patch_p95_px'))} px"
                     f"\n反向变换差异 P95：{self.number(structural.get('reverse_difference_p95_px'))} px"
                     "\n这些检查来自重叠图像结构，不是独立地标真值。")
        if quality.get("warnings"):
            text += "\n提示：" + "；".join(quality["warnings"])
        text += "\n拟合残差不等于真实配准精度，请放大检查稳定结构。"
        self.quality.setText(text)

    @guarded
    def refresh_image(self, *_):
        if not self.frame:
            return
        try:
            source, reference = self.get_image(self.frame), self.get_image(self.group.reference)
        except (ValueError, OSError) as exc:
            self.comparison.left.set_image(np.zeros((480, 640, 3), np.uint8))
            self.comparison.left_label.setText(str(exc))
            self.comparison.timer.stop()
            return
        candidate = self.candidate
        matrix = np.eye(3) if self.frame_id == self.group.reference_id else np.asarray(candidate.matrix) if candidate else None
        x, y, w, h = self.group.reference.roi()
        target = reference[y:y+h, x:x+w]
        warped = warp_image(source, matrix, self.group.reference) if matrix is not None else None
        common = self.region["common"] if self.region else None
        self.comparison.show_common = self.mask_checkbox.isChecked()
        self.comparison.alpha = self.opacity.value() / 100
        if self.enhancement_preview.isChecked() and self.view_mode.currentData() == "source":
            shown_source = cv2.cvtColor(preprocess_image(source, self.frame), cv2.COLOR_GRAY2BGR)
        else:
            shown_source = source
        self.comparison.set_data(shown_source, target, warped, self.frame.name, self.group.reference.name, common)
        mode = self.view_mode.currentData()
        if mode == "source" or (warped is None and mode not in {"reference", "side"}):
            if self.frame.crop:
                cx, cy, cw, ch = self.frame.roi()
                self.comparison.left.add_polygon([[cx, cy], [cx+cw-1, cy], [cx+cw-1, cy+ch-1], [cx, cy+ch-1]], "#38bdf8", True)
            for index, polygon in enumerate(self.frame.ignores):
                self.comparison.left.add_polygon(polygon)
                self.comparison.left.add_point(*polygon[0], f"忽略{index+1}", "#fb923c")
        if candidate and candidate.method != "nudge" and self.matches_checkbox.isChecked() and mode in {"overlay", "checker", "edge", "flash"}:
            offset = np.array([x, y])
            for edge in candidate.edges:
                # Inlier targets on the final edge already live in reference-original coordinates.
                if edge.get("target") != self.group.reference_id:
                    continue
                source_pts = np.asarray(edge.get("source_points", []))
                target_pts = np.asarray(edge.get("target_points", []))
                if len(source_pts):
                    projected = project_points(source_pts, np.asarray(edge["matrix"])) - offset
                    for index in range(0, len(source_pts), max(1, len(source_pts)//60)):
                        a, b = projected[index], target_pts[index]-offset
                        self.comparison.left.add_point(*b, "", "#34d399")
                        self.comparison.left.add_line(a, b)
        if candidate and candidate.id != self.frame.active_candidate:
            self.comparison.left_label.setText(self.comparison.left_label.text() + "  [浏览历史，未采用]")

    def preview_enhancement(self, checked):
        if checked:
            self.view_mode.setCurrentIndex(self.view_mode.findData("source"))
        self.refresh_image()

    def enhancement_mode_changed(self, *_):
        mode = self.enhancement.currentData()
        self.gamma.setEnabled(mode == "gamma")
        self.clahe.setEnabled(mode == "clahe")

    def view_mode_changed(self, *_):
        mode = self.view_mode.currentData()
        descriptions = {
            "overlay": "将当前图与参考图叠在一起，观察同一处结构是否重合。",
            "side": "参考图与当前图同步缩放和移动；窄栏时自动上下排列。",
            "flash": "交替显示参考图与当前图；结构跳动的位置可能未对齐。",
            "checker": "交错显示两张图的方格，观察跨方格的结构是否连续。",
            "edge": "绿色为参考图边界，紫色为当前图边界；观察边界是否重合。",
            "source": "查看当前原图；可在图上绘制裁剪范围和忽略区。",
            "reference": "查看参考图的有效范围，作为其他图像对齐的基准。",
        }
        self.view_hint.setText(descriptions[mode])
        for widget in (self.opacity, self.opacity_label, self.opacity_value):
            widget.setEnabled(mode == "overlay")
        self.mask_checkbox.setEnabled(mode not in {"source", "reference"})
        self.matches_checkbox.setEnabled(mode in {"overlay", "checker", "edge", "flash"})
        if hasattr(self, "comparison"):
            self.comparison.set_mode(mode)
            self.comparison.left.set_tool("pan")
            self.refresh_image()

    def opacity_changed(self, *_):
        self.opacity_value.setText(f"{self.opacity.value()}%")
        if hasattr(self, "comparison"):
            self.refresh_image()

    def workflow_tab_changed(self, index):
        if index == 3 and self.frame:
            self.mask_checkbox.setChecked(True)
            if self.view_mode.currentData() == "source":
                self.view_mode.setCurrentIndex(self.view_mode.findData("overlay"))

    def get_parameters(self):
        # Commit typed spin-box text even when a trial is triggered by a shortcut.
        for widget in (self.nfeatures, self.contrast, self.edge, self.sigma,
                       self.ratio, self.ransac, self.max_bridge_frames):
            if widget.hasFocus():
                widget.interpretText()
        parameters = Parameters(self.nfeatures.value(), self.contrast.value(), self.edge.value(), self.sigma.value(),
                                self.ratio.value(), self.ransac.value(), self.model_combo.currentData(),
                                self.auto_enhance.isChecked(), self.auto_bridge.isChecked(),
                                self.max_bridge_frames.value())
        parameters.validate()
        return parameters

    def set_parameters(self, parameters):
        for widget, value in [(self.nfeatures, parameters.nfeatures), (self.contrast, parameters.contrast),
                              (self.edge, parameters.edge), (self.sigma, parameters.sigma),
                              (self.ratio, parameters.ratio), (self.ransac, parameters.ransac),
                              (self.max_bridge_frames, parameters.max_bridge_frames)]:
            widget.setValue(value)
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(parameters.model)))
        self.auto_enhance.setChecked(parameters.auto_enhance)
        self.auto_bridge.setChecked(parameters.auto_bridge)

    def parameters_edited(self, *_):
        if not self.refreshing and self.group and hasattr(self, "parameter_timer"):
            # These are defaults for the NEXT experiment, not changes to immutable accepted candidates.
            self.group.parameters = self.get_parameters()
            self.parameter_timer.start()

    @guarded
    def persist_parameters(self):
        if self.project and not self.exporting:
            self.project.save()

    def smart_options_edited(self, *_):
        if not self.refreshing and self.group and hasattr(self, "parameter_timer"):
            self.group.smart_options = asdict(SmartOptions(self.smart_search_radius.value(), self.smart_ignore_annotation.isChecked()))
            # A running result computed with older options must not replace this state.
            if any(j["kind"] == "registration" for j in self.jobs.values()):
                self.revision += 1
            self.parameter_timer.start()

    @guarded
    def save_preset(self, *_):
        if not self.project:
            raise ValueError("请先新建项目")
        name, ok = QInputDialog.getText(self, "保存参数方案", "方案名称")
        if ok and name.strip():
            self.change()
            self.project.presets[name.strip()] = asdict(self.get_parameters())
            if self.group:
                self.group.parameters = self.get_parameters()
            self.commit("参数方案已保存")

    def load_preset(self, *_):
        name = self.preset_combo.currentData()
        parameters = Parameters(**self.project.presets[name]) if name and self.project else Parameters()
        self.set_parameters(parameters)
        self.message("已载入试验参数；现有已采用方案保持其原参数记录")

    def start_job(self, kind, function, callback):
        if kind != "common" and self.exporting:
            raise ValueError("请先完成或取消当前导出")
        previous = self.latest_jobs.get(kind)
        if previous in self.jobs:
            self.jobs[previous]["cancel"].set()
        job_id = uid()
        cancel = Event()
        task = Task(function, cancel)
        revision = self.revision
        project_dir = self.project.directory if self.project else None
        self.jobs[job_id] = {"kind": kind, "cancel": cancel, "task": task}
        self.latest_jobs[kind] = job_id
        def progress(message):
            if self.latest_jobs.get(kind) == job_id and not cancel.is_set():
                self.message(message)
                if kind == "registration":
                    self.trial_status.setText(message)
                    self.smart_status.setText(message)
        task.signals.progress.connect(progress)
        def finished(result, error):
            self.jobs.pop(job_id, None)
            current = (self.latest_jobs.get(kind) == job_id and self.project
                       and self.project.directory == project_dir and revision == self.revision
                       and (not cancel.is_set() or (kind == "export" and result is not None)))
            if current:
                if error:
                    exc, details = error
                    if isinstance(exc, Cancelled):
                        self.message("计算已取消")
                        if kind == "registration":
                            self.smart_status.setText("配准已取消，可重新开始")
                    elif kind == "common":
                        self.common_info.setText(str(exc))
                        self.export_hint.setText("暂不可导出：" + str(exc))
                        self.export_button.setEnabled(False)
                    else:
                        if kind == "registration":
                            self.trial_status.setText("试配未完成：" + str(exc))
                            self.smart_status.setText("配准未完成：" + str(exc))
                        self.report_error(str(exc), details)
                else:
                    try:
                        callback(result)
                    except Exception as exc:
                        self.report_error(str(exc), traceback.format_exc())
            elif kind != "common" and self.latest_jobs.get(kind) == job_id:
                self.message("任务已取消或设置已变化，结果未覆盖当前项目；可复用的计算缓存已保留")
                if kind == "registration":
                    self.trial_status.setText("试配已停止，可调整参数后重新开始")
                    self.smart_status.setText("配准已停止，可调整参数后重新开始")
            self.update_busy()
            if self.close_requested and not self.jobs:
                self.close()
        task.signals.finished.connect(finished)
        self.update_busy()
        self.pool.start(task)

    def update_busy(self):
        busy = any(job["kind"] != "common" for job in self.jobs.values())
        self.progress_bar.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.update_accept_all()
        if self.exporting:
            self.export_button.setEnabled(False)
        elif self.region:
            self.update_export_enabled()

    def cancel_jobs(self, *_):
        for job in self.jobs.values():
            job["cancel"].set()
        if self.jobs:
            self.message("正在停止后台任务；已完成的方案和缓存保留")

    @guarded
    def start_registration(self, all_frames=False, smart=False):
        self.require_frame()
        group = self.group
        ids = [f.id for f in group.frames] if all_frames else self.selected_ids() or [self.frame_id]
        ids = [fid for fid in ids if fid != group.reference_id and group.frame(fid).included and not group.frame(fid).locked]
        if not ids:
            raise ValueError("请选择未锁定且未剔除的待配准帧；已接受帧可先解除锁定再试验")
        parameters = self.get_parameters()
        self.change()
        group.parameters = parameters
        if self.smart_search_radius.hasFocus():
            self.smart_search_radius.interpretText()
        options = SmartOptions(self.smart_search_radius.value(), self.smart_ignore_annotation.isChecked())
        if smart:
            options.validate()
            group.smart_options = asdict(options)
        self.project.save()
        snapshot = copy.deepcopy(group)
        cache = self.project.root / "cache"
        group_id = group.id
        def work(cancel, progress):
            if smart:
                return SmartRegistrationEngine(cache, cancel, progress).register_smart(snapshot, ids, parameters, options)
            return RegistrationEngine(cache, cancel, progress).register(snapshot, ids, parameters)
        def done(result):
            self.change()
            target_group = next(g for g in self.project.groups if g.id == group_id)
            id_map = target_group.add_candidates(result["candidates"])
            for frame_id, candidate_id in result.get("recommendations", {}).items():
                frame = target_group.frame(frame_id)
                resolved = id_map.get(candidate_id, candidate_id)
                chosen = next((c for c in target_group.candidates if c.id == resolved), None)
                if not frame.locked and chosen and target_group.current(chosen):
                    frame.active_candidate, frame.status = chosen.id, "pending"
                    frame.note = result.get("review", {}).get(frame_id, "智能配准完成；请检查后接受。")
            for frame_id, reason in result["failures"].items():
                frame = target_group.frame(frame_id)
                if not frame.locked:
                    if target_group.candidate(frame) is None:
                        frame.status = "failed"
                    frame.note = reason
            self.preview_candidate_id = None
            summary = (f"{'智能配准完成' if smart else '试配完成'} · {len(ids)} 帧 · "
                       + (f"中间帧上限 {parameters.max_bridge_frames} 张" if parameters.auto_bridge else "直接配准")
                       + f" · {len(result['candidates'])} 个候选 · 待人工检查")
            if smart:
                summary += f" · 需补救 {len(result['failures'])} 帧 · 重点复核 {len(result.get('review', {}))} 帧"
            self.trial_status.setText(summary)
            if smart:
                self.smart_status.setText(summary)
            self.commit(summary)
            self.settings_tabs.setCurrentIndex(2)
            if self.view_mode.currentData() == "source":
                self.view_mode.setCurrentIndex(self.view_mode.findData("overlay"))
            if result["failures"]:
                self.report_error("部分帧需要补救：\n" + "\n".join(target_group.frame(fid).name + "：" + reason
                                                               for fid, reason in result["failures"].items()))
        self.start_job("registration", work, done)
        self.settings_tabs.setCurrentIndex(1)
        summary = (f"{'开始智能配准' if smart else '开始重新试配'} {len(ids)} 帧 · "
                   + (f"中间帧上限 {parameters.max_bridge_frames} 张" if parameters.auto_bridge else "直接配准")
                   + "；正在计算，相同配对会复用缓存")
        self.trial_status.setText(summary)
        if smart:
            self.smart_status.setText(summary)
        self.message(summary)

    @guarded
    def set_reference(self, *_):
        self.require_frame()
        if self.frame_id != self.group.reference_id:
            self.change()
            self.group.set_reference(self.frame_id)
            self.preview_candidate_id = None
            self.commit("参考帧已更换；已有方案保留为历史，相关结果需重新计算或复核")

    @guarded
    def edit_angle(self, *_):
        self.require_frame()
        angle, ok = QInputDialog.getDouble(self, "采集角度", self.frame.name, self.frame.angle, -36000, 36000, 3)
        if ok:
            self.change()
            self.frame.angle = angle
            self.group.frames.sort(key=lambda f: (f.angle, f.sequence))
            self.commit("角度已保存；已有几何变换不因角度标签改变而改写")

    @guarded
    def remap_angles(self, *_):
        self.require_frame()
        dialog = AngleDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            sequence, angle, step = dialog.values()
            self.change()
            for frame in self.group.frames:
                frame.angle = angle + (frame.sequence-sequence) * step
            self.group.frames.sort(key=lambda f: (f.angle, f.sequence))
            self.commit("整组角度已更新；参考帧保持当前选择")

    @guarded
    def toggle_included(self, *_):
        self.require_frame()
        if self.frame_id == self.group.reference_id:
            raise ValueError("参考帧不能剔除，请先更换参考帧")
        reason = ""
        if self.frame.included:
            reason, ok = QInputDialog.getText(self, "剔除此帧", "剔除原因（原文件仍保留）", text="配准效果不满意")
            if not ok:
                return
        self.change()
        self.group.set_included(self.frame_id, not self.frame.included, reason)
        self.commit("已更新保留帧及公共区域；中间帧依赖如受影响会标为待复核")

    @guarded
    def lock_changed(self, checked):
        if self.refreshing or not self.frame or self.frame_id == self.group.reference_id:
            return
        self.change()
        if checked:
            self.group.accept(self.frame_id)
        else:
            self.frame.locked = False
            if self.frame.status == "accepted":
                self.frame.status = "pending"
        self.commit("锁定状态已更新")

    @guarded
    def use_candidate(self, *_):
        self.require_frame()
        candidate = self.candidate
        if not candidate or not self.group.current(candidate):
            raise ValueError("此历史方案已过期或不属于当前参考帧，请重新试配")
        if self.frame.locked:
            raise ValueError("当前结果已锁定，请先解除锁定再采用其他方案")
        if self.frame.status == "stale":
            raise ValueError("此帧的依赖已变化，请重新试配或手动生成新方案后再采用")
        self.change()
        self.frame.active_candidate = candidate.id
        self.frame.status, self.frame.locked = "pending", False
        self.commit("已采用浏览方案，仍需检查并接受")

    @guarded
    def accept_frame(self, *_):
        self.require_frame()
        if self.frame_id == self.group.reference_id:
            return
        if self.frame.status == "accepted" and self.frame.locked and self.candidate and self.candidate.id == self.frame.active_candidate:
            self.message("当前采用方案已接受并锁定")
            return
        if not self.frame.included:
            raise ValueError("请先恢复此帧再验收")
        candidate = self.candidate
        if candidate and candidate.id != self.frame.active_candidate:
            if self.frame.locked:
                raise ValueError("正在浏览另一历史方案；请先解除锁定并采用该方案")
            if not self.group.current(candidate) or self.frame.status == "stale":
                raise ValueError("方案已过期，请重新试配")
        self.change()
        if candidate:
            self.frame.active_candidate = candidate.id
        self.group.accept(self.frame_id)
        self.commit("当前帧已接受并锁定；可切换下一帧检查")

    def acceptance_frames(self):
        if not self.group:
            return [], []
        ready, unresolved = [], []
        for frame in self.group.frames:
            if frame.id == self.group.reference_id or not frame.included or frame.locked:
                continue
            candidate = self.group.candidate(frame)
            if (frame.status in {"pending", "accepted"} and not frame.source_error
                    and candidate is not None and self.group.current(candidate)):
                ready.append(frame)
            else:
                unresolved.append(frame)
        return ready, unresolved

    def update_accept_all(self):
        ready, unresolved = self.acceptance_frames()
        busy = any(job["kind"] in {"registration", "export"} for job in self.jobs.values())
        self.accept_all_button.setEnabled(bool(ready) and not busy)
        if not self.group:
            hint = "试配完成后，可一键接受本组当前结果。"
        elif busy:
            hint = "请等待试配或导出结束，再一键接受结果。"
        else:
            locked = sum(f.locked for f in self.group.frames
                         if f.included and f.id != self.group.reference_id)
            hint = f"可接受 {len(ready)} 张 · 已锁定 {locked} 张（不含参考图）"
            if unresolved:
                hint += f"\n仍需单独处理 {len(unresolved)} 张：问题、过期或无有效结果的图像会跳过。"
        self.accept_all_hint.setText(hint)

    @guarded
    def accept_all_frames(self, *_):
        if not self.group:
            raise ValueError("请先导入图像并完成试配")
        if any(job["kind"] in {"registration", "export"} for job in self.jobs.values()):
            raise ValueError("请等待试配或导出结束，再一键接受结果")
        ready, unresolved = self.acceptance_frames()
        if not ready:
            self.message("没有可批量接受的结果；已锁定结果保持不变，问题或无效结果请单独处理")
            return
        self.change()
        for frame in ready:
            self.group.accept(frame.id)
        summary = f"已接受并锁定 {len(ready)} 张图像；原有锁定结果保持不变"
        if unresolved:
            summary += f"；仍有 {len(unresolved)} 张需单独处理"
        self.commit(summary)

    @guarded
    def mark_problem(self, *_):
        self.require_frame()
        if self.frame_id == self.group.reference_id:
            raise ValueError("当前帧是参考帧，可更换参考或调整区域")
        note, ok = QInputDialog.getText(self, "标记问题", "记录需要检查或补救的位置", text=self.frame.note)
        if ok:
            self.change()
            self.frame.note, self.frame.status, self.frame.locked = note, "problem", False
            self.commit("已标记问题，正式导出前需重新验收")

    @guarded
    def set_tool(self, tool):
        self.require_frame()
        if self.exporting:
            raise ValueError("导出期间仅可查看，完成后可继续编辑")
        self.view_mode.setCurrentIndex(self.view_mode.findData("source"))
        self.comparison.left.set_tool(tool)
        self.message("在原图上绘制裁剪范围" if tool == "crop" else "绘制仅用于匹配的忽略区；多边形用右键结束，Esc 取消")

    @guarded
    def region_created(self, kind, points):
        self.require_frame()
        self.change()
        if kind == "crop":
            self.frame.crop = list(map(int, points))
            self.frame.crop = list(self.frame.roi())
        else:
            self.frame.ignores.append(points)
        self.group.invalidate({self.frame_id})
        self.comparison.left.set_tool("pan")
        self.commit("区域已保存；相关方案需复核。仅忽略匹配的区域不会从最终图像扣除")

    @guarded
    def numeric_crop(self, *_):
        self.require_frame()
        dialog = QDialog(self)
        dialog.setWindowTitle("原图坐标中的裁剪范围")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        values = self.frame.roi()
        widgets = []
        for label, value, maximum in zip(("x", "y", "宽度", "高度"), values,
                                          (self.frame.width-2, self.frame.height-2, self.frame.width, self.frame.height)):
            spin = QSpinBox()
            spin.setRange(0 if label in {"x", "y"} else 2, maximum)
            spin.setValue(value)
            widgets.append(spin)
            form.addRow(label, spin)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            x, y, w, h = [widget.value() for widget in widgets]
            if x+w > self.frame.width or y+h > self.frame.height:
                raise ValueError("裁剪范围不能超出原图边界")
            self.region_created("crop", [x, y, w, h])

    @guarded
    def clear_crop(self, *_):
        self.require_frame()
        self.change()
        self.frame.crop = None
        self.group.invalidate({self.frame_id})
        self.commit("当前帧裁剪已清除")

    @guarded
    def remove_ignore(self, *_):
        self.require_frame()
        if self.frame.ignores:
            self.change()
            self.frame.ignores.pop()
            self.group.invalidate({self.frame_id})
            self.commit("最后一个忽略区已删除")

    @guarded
    def clear_ignores(self, *_):
        self.require_frame()
        self.change()
        self.frame.ignores = []
        self.group.invalidate({self.frame_id})
        self.commit("忽略区已清空")

    @guarded
    def apply_regions_group(self, *_):
        self.require_frame()
        crop, ignores = copy.deepcopy(self.frame.crop), copy.deepcopy(self.frame.ignores)
        for other in self.group.frames:
            if crop:
                test = copy.deepcopy(other)
                test.crop = crop
                test.roi()
        self.change()
        for other in self.group.frames:
            other.crop, other.ignores = copy.deepcopy(crop), copy.deepcopy(ignores)
            if other.crop:
                other.crop = list(other.roi())
        self.group.invalidate({f.id for f in self.group.frames})
        self.commit("整组区域已应用，可为单帧继续修改；可在顶部撤销")

    @guarded
    def apply_enhancement(self, whole_group=False):
        self.require_frame()
        self.change()
        frames = self.group.frames if whole_group else [self.frame]
        for frame in frames:
            frame.enhancement = self.enhancement.currentData()
            frame.gamma, frame.clahe_clip = self.gamma.value(), self.clahe.value()
        self.group.invalidate({f.id for f in frames})
        self.commit("匹配增强已保存；最终导出仍使用原图颜色与亮度")

    @guarded
    def manual_points(self, *_):
        self.require_frame()
        if self.frame_id == self.group.reference_id or not self.frame.included:
            raise ValueError("请选择保留的待配准帧")
        if self.frame.locked:
            raise ValueError("请先解除当前帧锁定，再创建补救方案")
        dialog = ManualPointsDialog(copy.deepcopy(self.group), copy.deepcopy(self.frame), self.get_parameters(),
                                    self.project.root / "cache", self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.change()
            self.frame.manual_points = dialog.points
            candidate = dialog.result_candidate
            RegistrationEngine(self.project.root / "cache").make_thumbnail(self.group, candidate)
            self.group.add_candidates([candidate])
            self.frame.active_candidate, self.frame.status = candidate.id, "pending"
            self.preview_candidate_id = candidate.id
            self.commit("手动方案已保存；独立检查点不参与拟合，结果仍需验收")
            self.settings_tabs.setCurrentIndex(2)

    @guarded
    def nudge(self, *_):
        self.require_frame()
        if self.frame_id == self.group.reference_id:
            raise ValueError("参考图是对齐基准，无需微调；请在左侧选择其他图像")
        if self.frame.locked:
            raise ValueError("请先取消“锁定当前结果”，再生成微调方案")
        candidate = nudge_candidate(self.group, self.frame, self.dx.value(), self.dy.value(), self.rotation.value())
        self.change()
        RegistrationEngine(self.project.root / "cache").make_thumbnail(self.group, candidate)
        self.group.add_candidates([candidate])
        self.frame.active_candidate, self.frame.status = candidate.id, "pending"
        self.preview_candidate_id = candidate.id
        self.dx.setValue(0)
        self.dy.setValue(0)
        self.rotation.setValue(0)
        self.commit("已生成微调候选；旧拟合误差不作为新变换的测量结果")
        self.settings_tabs.setCurrentIndex(2)

    def request_common(self):
        self.region = None
        self.export_button.setEnabled(False)
        if self.group:
            self.common_info.setText("更新公共区域预览…")
            self.export_hint.setText("正在检查导出条件…")
            self.common_timer.start()
        else:
            self.common_info.setText("导入并配准后显示公共区域。")
            self.export_hint.setText("请先导入图像并完成试配。")

    def compute_common(self):
        if not self.group:
            return
        snapshot = copy.deepcopy(self.group)
        group_id = self.group_id
        def done(region):
            if group_id != self.group_id:
                return
            self.region = region
            accepted = sum(f.id == self.group.reference_id or f.status == "accepted"
                           for f in self.group.frames if f.included)
            w, h = region["size"]
            prefix = "公共区域" if not region["problems"] else "暂定公共区域（尚未全部就绪）"
            text = (f"{prefix}\n保留 {region['included']} 张 · 可参与对齐 {region['ready']} 张\n"
                    f"已确认 {accepted}/{region['included']} 张（含参考图）\n"
                    f"输出尺寸 {w} × {h} 像素\n共同覆盖范围占画面 {region['fraction']:.1%}")
            if region["problems"]:
                text += "\n" + "\n".join(region["problems"][:2])
            self.common_info.setText(text)
            self.update_export_enabled()
            if self.mask_checkbox.isChecked():
                self.refresh_image()
        self.start_job("common", lambda cancel, progress: common_region(snapshot, cancel=cancel), done)

    def update_export_enabled(self):
        enabled = bool(self.group and self.region and not self.region["problems"] and not self.exporting)
        if enabled:
            enabled = all(f.id == self.group.reference_id or f.status == "accepted"
                          for f in self.group.frames if f.included)
            enabled = enabled and self.region["fraction"] > 0
        self.export_button.setEnabled(enabled)
        if self.exporting:
            hint = "正在导出，请等待完成。"
        elif not self.group:
            hint = "请先导入图像并完成试配。"
        elif not self.region:
            hint = "正在检查公共区域，请稍候。"
        elif self.region["problems"]:
            hint = "暂不可导出：部分图像尚未配准或需要复核，请返回“试配”或“检查”。"
        elif self.region["fraction"] <= 0:
            hint = "暂不可导出：图像没有共同覆盖范围，请检查配准和裁剪设置。"
        elif not enabled:
            hint = "暂不可导出：请在“检查”页逐帧接受或一键接受本组当前结果。"
        else:
            hint = "所有保留图像已确认，可以导出。"
        self.export_hint.setText(hint)
        self.export_button.setToolTip(hint)

    @guarded
    def choose_output(self, *_):
        if not self.project:
            raise ValueError("请先新建项目")
        directory = QFileDialog.getExistingDirectory(self, "选择独立输出目录",
                                                     self.preferences.directory("output", self.project.export_root or self.root / "Dataset" / "Registered"))
        if directory:
            self.change()
            self.preferences.remember_directory("output", directory)
            self.project.export_root = directory
            self.commit("输出目录已保存；每次导出均生成新版本")

    @guarded
    def start_export(self, *_):
        self.require_frame()
        if not self.project.export_root:
            self.choose_output()
        if not self.project.export_root:
            return
        snapshot = copy.deepcopy(self.group)
        output, cache = self.project.export_root, self.project.root / "cache"
        def done(result):
            # finished() removes the export job before this callback.
            self.change()
            self.project.exports.append(result)
            self.commit(f"导出完成并通过像素校验 · {result['path']}")
            if not self.close_requested:
                QMessageBox.information(self, "导出完成", f"已导出 {result['frames']} 张图像。\n公共区域占画布 {result['common_fraction']:.1%}\n\n{result['path']}")
        self.start_job("export", lambda cancel, progress: export_group(snapshot, output, cache, cancel, progress), done)

    @guarded
    def rename_group(self, *_):
        self.require_frame()
        name, ok = QInputDialog.getText(self, "重命名图像组", "组名", text=self.group.name)
        if ok and name.strip():
            if any(g.id != self.group.id and g.name == name.strip() for g in self.project.groups):
                raise ValueError("组名已存在")
            self.change()
            self.group.name = name.strip()
            self.commit("图像组已重命名")

    @guarded
    def move_frames(self, *_):
        self.require_frame()
        selected = self.selected_ids() or [self.frame_id]
        choices = [g.name for g in self.project.groups if g.id != self.group_id]
        name, ok = QInputDialog.getItem(self, "调整分组", "目标组名（可输入新名称）", choices, 0, True)
        if not ok or not name.strip() or name.strip() == self.group.name:
            return
        self.change()
        old_group = self.group
        target = next((g for g in self.project.groups if g.name == name.strip()), None)
        moved = [f for f in old_group.frames if f.id in selected]
        if target is None:
            target = Group(uid(), name.strip(), [], moved[0].id)
            self.project.groups.append(target)
        old_group.invalidate(set(selected))
        target.candidates.extend(c for c in old_group.candidates if c.frame_id in selected)
        old_group.candidates = [c for c in old_group.candidates if c.frame_id not in selected]
        old_group.frames = [f for f in old_group.frames if f.id not in selected]
        for frame in moved:
            frame.active_candidate, frame.status, frame.locked = None, "unprocessed", False
        target.frames.extend(moved)
        target.frames.sort(key=lambda f: (f.angle, f.sequence))
        if old_group.frames:
            if old_group.reference_id in selected:
                old_group.set_reference(min(old_group.frames, key=lambda f: abs(f.angle)).id)
        else:
            self.project.groups.remove(old_group)
        target.reference.included, target.reference.status, target.reference.locked = True, "reference", True
        self.group_id, self.frame_id, self.preview_candidate_id = target.id, moved[0].id, None
        self.commit("分组已更新；历史方案仍保留，新的参考关系需要重新试配")

    @guarded
    def relocate_frame(self, *_):
        self.require_frame()
        path, _ = QFileDialog.getOpenFileName(self, "重新定位或更新源图引用", self.image_directory(), "8 位图像 (*.jpg *.jpeg *.png)")
        if not path:
            return
        self.preferences.remember_directory("images", Path(path).parent)
        image = read_image(path)
        fingerprint = file_hash(path)
        self.change()
        frame = self.frame
        changed = fingerprint != frame.sha256
        frame.path, frame.sha256 = str(Path(path).resolve()), fingerprint
        frame.width, frame.height = image.shape[1], image.shape[0]
        frame.source_error = ""
        if frame.crop:
            try:
                frame.crop = list(frame.roi())
            except ValueError:
                frame.crop = None
        if changed:
            self.group.invalidate({frame.id})
        self.image_cache.clear()
        self.watch_sources()
        self.commit("源图引用已更新；内容发生变化的相关方案需重新试配")

    @guarded
    def delete_frames(self, *_):
        group = self.group
        selected = set(self.selected_ids())
        if not group or not selected:
            return
        if self.exporting:
            raise ValueError("正在导出，请先完成或取消导出，再删除图像")
        removed = [frame for frame in group.frames if frame.id in selected]
        remaining = [frame for frame in group.frames if frame.id not in selected]
        replacement = None
        if group.reference_id in selected and remaining:
            replacement = next((frame for frame in remaining if frame.included and not frame.source_error), None)
            if replacement is None:
                raise ValueError("删除参考图前，请先将另一张原图可用的保留图像设为参考图；也可全选删除本组图像")
        revision = self.revision
        dialog = QMessageBox(self)
        dialog.setObjectName("deleteFramesDialog")
        dialog.setWindowTitle("删除所选图像")
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setText(f"从项目中删除所选的 {len(removed)} 张图像？")
        details = "原始文件和已导出的文件保留。删除后可通过顶部“撤销”恢复。"
        if replacement:
            details += f"\n参考图将改为“{replacement.name}”，其余图像的配准结果需重新试配或复核。"
        elif not remaining:
            details += "\n本组将一并移除，仍可继续导入图像。"
        elif any(frame.locked for frame in removed):
            details += "\n所选图像包含已锁定结果，也将从项目中移除。"
        names = "\n".join(frame.name for frame in removed[:5])
        if len(removed) > 5:
            names += f"\n…另有 {len(removed)-5} 张"
        dialog.setInformativeText(details + "\n\n" + names)
        delete_button = dialog.addButton("从项目中删除", QMessageBox.ButtonRole.AcceptRole)
        cancel_button = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.setEscapeButton(cancel_button)
        dialog.exec()
        if dialog.clickedButton() != delete_button:
            return
        if revision != self.revision:
            self.message("项目状态已更新，请重新选择要删除的图像")
            return
        self.change()
        self.cancel_jobs()
        group.invalidate(selected)
        group.candidates = [candidate for candidate in group.candidates if candidate.frame_id not in selected]
        first_row = min(i for i, frame in enumerate(group.frames) if frame.id in selected)
        group.frames = remaining
        if replacement:
            group.set_reference(replacement.id)
        if not remaining:
            group_index = self.project.groups.index(group)
            self.project.groups.remove(group)
            self.group_id = (self.project.groups[min(group_index, len(self.project.groups)-1)].id
                             if self.project.groups else None)
            self.frame_id = None
        elif self.frame_id in selected:
            self.frame_id = remaining[min(first_row, len(remaining)-1)].id
        self.preview_candidate_id = None
        self.region = None
        self.image_cache.clear()
        self.watch_sources()
        self.commit(f"已从项目删除 {len(removed)} 张图像；原始文件保留，可撤销")

    def frame_menu(self, position):
        item = self.frame_list.itemAt(position)
        if item is None:
            return
        selection = (QItemSelectionModel.SelectionFlag.NoUpdate if item.isSelected()
                     else QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.frame_list.setCurrentItem(item, selection)
        menu = QMenu(self)
        menu.addAction("设为参考帧", self.set_reference)
        menu.addAction("修改采集角度", self.edit_angle)
        menu.addAction("剔除 / 恢复", self.toggle_included)
        menu.addAction("移动所选帧到其他组", self.move_frames)
        menu.addAction("重新定位 / 更新源图", self.relocate_frame)
        menu.addSeparator()
        delete_action = menu.addAction(f"删除所选图像（{len(self.selected_ids())} 张）", self.delete_frames)
        delete_action.setShortcut(QKeySequence(self.shortcuts["delete_frames"]))
        delete_action.setEnabled(not self.exporting)
        menu.exec(self.frame_list.viewport().mapToGlobal(position))

    def watch_sources(self):
        existing = self.watcher.files() + self.watcher.directories()
        if existing:
            self.watcher.removePaths(existing)
        if self.project:
            files = [f.path for g in self.project.groups for f in g.frames if Path(f.path).is_file()]
            directories = sorted({str(Path(f.path).parent) for g in self.project.groups for f in g.frames if Path(f.path).parent.is_dir()})
            if files or directories:
                self.watcher.addPaths(list(dict.fromkeys(files + directories)))

    @guarded
    def sources_changed(self, *_):
        if not self.project:
            return
        previous = {(f.id, f.source_error) for g in self.project.groups for f in g.frames}
        problems = self.project.verify_sources()
        current = {(f.id, f.source_error) for g in self.project.groups for f in g.frames}
        self.watch_sources()
        if previous != current:
            self.revision += 1
            self.image_cache.clear()
            self.project.save()
            self.refresh_all()
            self.message("原图变化已检测，相关结果标为待复核；请恢复或重新定位源文件")
        elif not problems:
            self.message("原图内容哈希检查通过")

    @guarded
    def show_record(self, *_):
        self.require_frame()
        data = {"frame": asdict(self.frame), "candidate": asdict(self.candidate) if self.candidate else None}
        RecordDialog("完整参数与几何记录（可复制）", data, self).exec()

    @guarded
    def open_directory(self, directory):
        if directory and Path(directory).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(directory).resolve())))

    def open_last_export(self, *_):
        if self.project:
            runs = [run for run in self.project.exports if run.get("group_id") == self.group_id]
            if runs:
                self.open_directory(runs[-1]["path"])
            else:
                self.message("当前组尚无正式导出")

    def show_help(self, *_):
        text = ("1. 新建项目后导入文件，填写序号与角度映射；多组可按文件名前缀建立。\n"
                "2. 选择参考帧。裁剪会影响有效范围；忽略区只排除特征匹配。\n"
                "3. Ctrl / Shift 多选少量帧试配。底部历史可直接比较，采用与浏览是独立操作。\n"
                "4. 满意后将参数应用整组。已接受并锁定的帧自动跳过。\n"
                "5. 检查稳定裂隙与晶界；需要时用增强、中间帧、对应点或微调补救。\n"
                "   “试配”页可选智能配准：自动比较常规、增强、缩放特征与结构补救；结果仍需检查，不自动接受。\n"
                "6. 可先手动锁定指定方案，再在“检查”页一键接受本组其余当前结果；查看公共区域后导出。\n\n"
                "快捷键和鼠标操作请查看顶部“快捷键设置”，可修改并保存快捷键。\n"
                "项目会自动保存；撤销不会删除已导出的文件。剔除的图像仍保留在项目中。\n\n"
                "左侧可用 Ctrl / Shift 多选、Ctrl+A 全选；按 Delete 或右键删除所选图像。\n"
                "删除仅移除项目中的图像及其方案，原始文件保留，可撤销；删除参考图会提示更换参考及重新试配。\n\n"
                "灰度、Gamma 和 CLAHE 只用于匹配。最终图像均从原始颜色图通过组合矩阵直接重采样一次。\n"
                "拟合残差不是独立配准精度。手动工具中的紫色检查点不参与拟合。\n"
                "首次试配建议在参考原图上将右下角比例尺圈为忽略矩形，然后应用整组。")
        QMessageBox.information(self, "使用说明", text)

    def apply_shortcuts(self):
        for key, action in (("save", self.action_save), ("undo", self.action_undo),
                            ("accept_global", self.action_accept)):
            action.setShortcut(QKeySequence(self.shortcuts[key]))

    @guarded
    def show_shortcut_settings(self, *_):
        dialog = ShortcutSettingsDialog(self.shortcuts, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.shortcuts = save_shortcuts(self.root, dialog.values)
            self.apply_shortcuts()
            self.message("快捷键设置已保存，重启后仍然生效")

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and watched in {self.frame_list, self.comparison.left, self.comparison.right}:
            pressed = shortcut_text(QKeySequence(event.keyCombination()))
            if watched == self.frame_list and self.shortcuts["delete_frames"] and self.shortcuts["delete_frames"] == pressed:
                if not event.isAutoRepeat():
                    self.delete_frames()
                return True
            command = next((key for key in ("previous_frame", "next_frame", "accept_frame", "toggle_included")
                            if self.shortcuts[key] and self.shortcuts[key] == pressed), None)
            if command in {"previous_frame", "next_frame"} and self.frame_list.count():
                step = 1 if command == "next_frame" else -1
                row = max(0, min(self.frame_list.count()-1, self.frame_list.currentRow()+step))
                self.frame_list.setCurrentRow(row)
                return True
            if command == "accept_frame":
                self.accept_frame()
                return True
            if command == "toggle_included":
                self.toggle_included()
                return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event):
        self.comparison.timer.stop()
        self.common_timer.stop()
        self.source_timer.stop()
        self.parameter_timer.stop()
        if self.jobs:
            self.close_requested = True
            self.cancel_jobs()
            event.ignore()
            return
        if self.project:
            self.project.save()
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Thin-section registration workbench")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--self-test", action="store_true", help="open, render, and exit for packaged-app verification")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args(argv)
    application = QApplication([sys.argv[0]])
    application.setApplicationName("ThinSectionWorkbench")
    application.setFont(QFont("Microsoft YaHei UI", 9))
    window = MainWindow()
    if args.project is None and not args.self_test:
        try:
            if window.preferences.last_project:
                path = Path(window.preferences.last_project)
                if path.is_dir() or (path.name == "project.json" and path.is_file()):
                    args.project = path
        except (OSError, ValueError):
            pass
    if args.project:
        try:
            window.open_project_path(args.project)
        except Exception as exc:
            QMessageBox.critical(window, "项目无法打开", str(exc))
    window.show()
    if args.self_test:
        def capture_and_close():
            if args.capture:
                args.capture.parent.mkdir(parents=True, exist_ok=True)
                window.grab().save(str(args.capture))
            window.close()
        QTimer.singleShot(2000, capture_and_close)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
