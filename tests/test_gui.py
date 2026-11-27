from pathlib import Path
from threading import Event
import copy
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QMenu, QMenuBar, QMessageBox, QScrollArea,
                               QStyle, QStyleOptionSpinBox, QToolBar)

from thinreg.app import MainWindow
from thinreg.dialogs import AngleDialog, ManualPointsDialog, ShortcutSettingsDialog
from thinreg.engine import RegistrationEngine, nudge_candidate, project_points
from thinreg.model import Project
from thinreg.shortcuts import DEFAULT_SHORTCUTS, load_shortcuts, save_shortcuts, validate_shortcuts


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def wait_until(predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        QTest.qWait(20)
    assert predicate(), "GUI task did not finish before deadline"


@pytest.fixture
def window(application, image_group):
    project, group, _ = image_group
    instance = MainWindow(project.root.parent)
    instance.errors = []
    instance.report_error = lambda text, details="": instance.errors.append(text)
    instance.load_project_object(project)
    instance.show()
    QTest.qWait(100)
    yield instance
    instance.cancel_jobs()
    wait_until(lambda: not instance.jobs)
    instance.close()
    application.processEvents()


@pytest.mark.parametrize("saved", [False, True], ids=["empty-directory", "saved-empty-project"])
@pytest.mark.parametrize("import_method", ["import_images", "import_folder"])
def test_reopen_empty_project_and_import(application, image_group, tmp_path, monkeypatch, saved, import_method):
    _, source_group, _ = image_group
    directory = tmp_path / "existing.irproj"
    directory.mkdir()
    if saved:
        first = MainWindow(tmp_path)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(directory), ""))
        assert first.new_project()
        first.close()
        application.processEvents()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(directory))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **kw: ([f.path for f in source_group.frames], ""))
    monkeypatch.setattr(AngleDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    instance = MainWindow(tmp_path)
    errors = []
    instance.report_error = lambda text, details="": errors.append(text)
    monkeypatch.setattr(instance, "new_project", lambda: pytest.fail("Import must use the reopened project"))
    try:
        instance.open_project()
        assert instance.project is not None
        assert instance.project.root == directory
        assert instance.project.groups == []
        assert (directory / "project.json").is_file()
        if import_method == "import_folder":
            monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(Path(source_group.frames[0].path).parent))
        getattr(instance, import_method)()
        wait_until(lambda: not instance.jobs)
        assert not errors, errors
        assert instance.project.root == directory
        assert instance.frame_list.count() == 2
        instance.close()
        application.processEvents()

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(directory))
        reopened = MainWindow(tmp_path)
        reopened.report_error = lambda text, details="": errors.append(text)
        try:
            reopened.open_project()
            assert not errors, errors
            assert reopened.project.root == directory
            assert reopened.frame_list.count() == 2
        finally:
            reopened.cancel_jobs()
            wait_until(lambda: not reopened.jobs)
            reopened.close()
    finally:
        instance.cancel_jobs()
        wait_until(lambda: not instance.jobs)
        instance.close()
        application.processEvents()


@pytest.mark.parametrize("contents", [None, ("notes.txt", b"keep me"), ("project.json", b"invalid JSON")],
                         ids=["ordinary-directory", "nonempty-project-directory", "invalid-project-file"])
def test_open_invalid_project_preserves_files_and_current_project(window, tmp_path, monkeypatch, contents):
    directory = tmp_path / ("ordinary" if contents is None else "invalid.irproj")
    directory.mkdir()
    if contents:
        (directory / contents[0]).write_bytes(contents[1])
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    original = window.project
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(directory))
    window.open_project()
    assert window.errors
    assert window.project is original
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before


def test_open_project_cancel_preserves_current_project(window, monkeypatch):
    original = window.project
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: "")
    window.open_project()
    assert window.project is original
    assert not window.errors


def test_project_json_path_still_opens(window):
    directory = window.project.root
    window.open_project_path(directory / "project.json")
    assert window.project.root == directory
    assert window.frame_list.count() == 2
    assert not window.errors


@pytest.mark.parametrize("method", ["import_images", "import_folder", "relocate_frame"])
def test_source_dialogs_share_last_directory_after_restart(window, monkeypatch, method):
    window.frame_list.setCurrentRow(1)
    directory = window.root / "原图 with spaces"
    directory.mkdir()
    image = directory / "selected.png"
    image.write_bytes(Path(window.frame.path).read_bytes())
    choices = {"import_images": ("getOpenFileNames", ([str(image)], "")),
               "import_folder": ("getExistingDirectory", str(directory)),
               "relocate_frame": ("getOpenFileName", (str(image), ""))}
    dialog_method, result = choices[method]
    starts = []
    def select(*args, **kwargs):
        starts.append(args[2])
        return result
    monkeypatch.setattr(QFileDialog, dialog_method, select)
    monkeypatch.setattr(window, "import_paths", lambda paths: None)
    original_directory = str(Path(window.frame.path).parent)
    getattr(window, method)()
    assert starts == [original_directory]
    assert window.image_directory() == str(directory)
    state = (window.root / ".workbench-state.json").read_bytes()
    reopened = MainWindow(window.root)
    reopened.errors = []
    reopened.report_error = lambda text, details="": reopened.errors.append(text)
    try:
        reopened.load_project_object(Project.load(window.project.root))
        assert reopened.preferences.last_project == window.project.directory
        for operation, (dialog_method, _) in choices.items():
            starts.clear()
            def cancel(*args, **kwargs):
                starts.append(args[2])
                return "" if dialog_method == "getExistingDirectory" else ([], "") if dialog_method == "getOpenFileNames" else ("", "")
            monkeypatch.setattr(QFileDialog, dialog_method, cancel)
            getattr(reopened, operation)()
            assert starts == [str(directory)]
        assert (window.root / ".workbench-state.json").read_bytes() == state
        assert not reopened.errors
    finally:
        reopened.cancel_jobs()
        wait_until(lambda: not reopened.jobs)
        reopened.close()
    assert not window.errors, window.errors


@pytest.mark.parametrize("method", ["new_project", "open_project"])
def test_project_dialogs_remember_parent_and_preserve_other_paths(window, monkeypatch, method):
    directory = window.root / "项目 with spaces"
    directory.mkdir()
    selected = directory / "chosen.irproj"
    if method == "open_project":
        Project("chosen").save(selected)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(selected))
    else:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(selected), ""))
    source_dir = Path(window.frame.path).parent
    window.preferences.remember_directory("images", source_dir)
    window.preferences.remember_directory("output", window.root)
    getattr(window, method)()
    assert window.project.directory == str(selected)
    reopened = MainWindow(window.root)
    try:
        assert reopened.preferences.last_project == str(selected)
        assert reopened.image_directory() == str(source_dir)
        assert reopened.preferences.directory("output", directory) == str(window.root)
        starts = []
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: starts.append(a[2]) or "")
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (starts.append(a[2]) or "", ""))
        reopened.open_project()
        reopened.new_project()
        assert starts[0] == str(directory)
        assert Path(starts[1]).parent == directory
        assert Path(starts[1]).name.startswith("Project_") and Path(starts[1]).suffix == ".irproj"
        assert reopened.preferences.last_project == str(selected)
    finally:
        reopened.close()
    assert not window.errors, window.errors


def test_output_dialog_keeps_last_directory_after_undo_and_restart(window, monkeypatch):
    directory = window.root / "输出 with spaces"
    directory.mkdir()
    old_output = window.project.export_root
    source_dir = Path(window.frame.path).parent
    window.preferences.remember_directory("images", source_dir)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(directory))
    window.choose_output()
    assert Project.load(window.project.root).export_root == str(directory)
    window.undo()
    assert window.project.export_root == old_output
    reopened = MainWindow(window.root)
    try:
        reopened.load_project_object(Project.load(window.project.root))
        starts = []
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: starts.append(a[2]) or "")
        reopened.choose_output()
        assert starts == [str(directory)]
        assert reopened.project.export_root == old_output
        assert reopened.undo_stack == []
        assert reopened.image_directory() == str(source_dir)
    finally:
        reopened.cancel_jobs()
        wait_until(lambda: not reopened.jobs)
        reopened.close()
    assert not window.errors, window.errors


def test_bridge_count_keyboard_input_and_project_restore(window, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QSpinBox

    assert window.auto_bridge.text() == "自动比较中间帧路径"
    assert isinstance(window.max_bridge_frames, QSpinBox)
    assert window.max_bridge_frames.value() == 2
    window.auto_bridge.setChecked(True)
    window.settings_tabs.setCurrentIndex(1)
    window.max_bridge_frames.setFocus()
    window.max_bridge_frames.selectAll()
    QTest.keyClicks(window.max_bridge_frames, "5")
    QTest.keyClick(window.max_bridge_frames, Qt.Key.Key_Return)
    assert window.get_parameters().max_bridge_frames == 5
    assert window.group.parameters.max_bridge_frames == 5
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("bridge-five", True))
    window.save_preset()
    saved = Project.load(window.project.root)
    assert saved.groups[0].parameters.max_bridge_frames == 5
    assert saved.presets["bridge-five"]["max_bridge_frames"] == 5
    window.load_project_object(saved)
    assert window.max_bridge_frames.value() == 5
    window.auto_bridge.setChecked(False)
    assert not window.max_bridge_frames.isEnabled()
    assert window.max_bridge_frames.value() == 5
    legacy = saved.to_dict()
    del legacy["groups"][0]["parameters"]["max_bridge_frames"]
    window.load_project_object(Project.from_dict(legacy, str(saved.root)))
    assert window.max_bridge_frames.value() == 2
    assert not window.errors, window.errors


def test_single_navigation_and_spin_buttons_at_minimum_window_size(window):
    assert not window.findChildren(QMenuBar)
    toolbars = window.findChildren(QToolBar)
    assert len(toolbars) == 1
    toolbar = toolbars[0]
    labels = [action.text() for action in toolbar.actions()]
    assert "打开当前示例" not in labels
    assert "快捷键设置" in labels
    assert "接受当前帧" not in labels
    window.resize(1060, 680)
    window.settings_tabs.setCurrentIndex(1)
    window.auto_bridge.setChecked(True)
    QTest.qWait(50)
    for action in toolbar.actions():
        widget = toolbar.widgetForAction(action)
        if widget:
            assert widget.isVisible()
            assert toolbar.rect().contains(widget.geometry())
    spin = window.max_bridge_frames
    assert spin.width() == 84
    scroll = spin.parentWidget()
    while not isinstance(scroll, QScrollArea):
        scroll = scroll.parentWidget()
    field = spin.rect().translated(spin.mapTo(scroll.viewport(), QPoint()))
    assert scroll.viewport().rect().contains(field)
    option = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    for control, expected in [(QStyle.SubControl.SC_SpinBoxUp, 3), (QStyle.SubControl.SC_SpinBoxDown, 2)]:
        rect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, spin)
        assert spin.rect().contains(rect)
        QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=rect.center())
        assert spin.value() == expected


def test_column_handles_drag_and_controls_remain_usable(window):
    from thinreg.layout import AdaptiveRow

    window.resize(1540, 1000)
    splitter = window.column_splitter
    splitter.setSizes([240, 900, 360])
    QTest.qWait(80)
    for index, distance in [(1, 180), (2, -200)]:
        before = splitter.sizes()
        handle = splitter.handle(index)
        start = handle.rect().center()
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(handle, start + QPoint(distance, 0), delay=40)
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=start + QPoint(distance, 0))
        QTest.qWait(120)
        after = splitter.sizes()
        assert abs(after[index-1] - before[index-1]) > 60, (before, after)
    assert splitter.sizes()[2] > 420  # The operation column no longer has a fixed width cap.
    for sizes in ([170, 1100, 280], [500, 600, 280], [170, 300, 1000]):
        splitter.setSizes(sizes)
        for index, scroll in enumerate(window.workflow_scrolls):
            window.settings_tabs.setCurrentIndex(index)
            QTest.qWait(70)
            page = scroll.widget()
            assert page.width() <= scroll.viewport().width()
            for row in page.findChildren(AdaptiveRow):
                if row.isVisible():
                    assert row.height() >= row.heightForWidth(row.width())
                    for child in row.widgets:
                        assert child.height() >= child.sizeHint().height()
                        assert row.rect().contains(child.geometry())
    window.settings_tabs.setCurrentIndex(2)
    scroll = window.workflow_scrolls[2]
    scroll.ensureWidgetVisible(window.rotation)
    QTest.qWait(50)
    rect = window.rotation.rect().translated(window.rotation.mapTo(scroll.viewport(), QPoint()))
    assert scroll.viewport().rect().contains(rect)
    window.view_mode.setCurrentIndex(window.view_mode.findData("side"))
    QTest.qWait(50)
    from PySide6.QtWidgets import QBoxLayout
    assert window.comparison.views_layout.direction() == QBoxLayout.Direction.TopToBottom
    window.view_mode.setCurrentIndex(window.view_mode.findData("overlay"))
    QTest.qWait(80)
    window.fit_previews()
    view = window.comparison.left
    expected_scale = min(view.viewport().width() / view.image_shape[1],
                         view.viewport().height() / view.image_shape[0])
    assert view.transform().m11() > expected_scale * .9


def test_nudge_direction_labels_match_the_transform(window):
    from thinreg.engine import nudge_candidate

    window.frame_list.setCurrentRow(1)
    window.start_registration(False)
    wait_until(lambda: not window.jobs)
    frame, group = window.frame, window.group
    base = group.candidate(frame)
    nudged = nudge_candidate(group, frame, 2, -3, 0)
    point = np.array([[140., 100.]])
    np.testing.assert_allclose(project_points(point, np.array(nudged.matrix)) -
                               project_points(point, np.array(base.matrix)), [[2., -3.]])
    rotated = nudge_candidate(group, frame, 0, 0, 1)
    transform = np.array(rotated.quality["post_transform"])
    x, y, width, height = group.reference.roi()
    right_of_center = np.array([[x+(width-1)/2+10, y+(height-1)/2]])
    assert project_points(right_of_center, transform)[0, 1] < right_of_center[0, 1]
    assert "向右" in window.dx.toolTip()
    assert "向下" in window.dy.toolTip()
    assert "逆时针" in window.rotation.toolTip()


def test_shortcut_settings_apply_cancel_and_restart(window, monkeypatch):
    def edit(dialog):
        dialog.editors["next_frame"].setKeySequence(QKeySequence("N"))
        dialog.editors["save"].setKeySequence(QKeySequence("Ctrl+Shift+S"))
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(ShortcutSettingsDialog, "exec", edit)
    window.show_shortcut_settings()
    assert window.shortcuts["next_frame"] == "N"
    assert window.action_save.shortcut() == QKeySequence("Ctrl+Shift+S")
    assert load_shortcuts(window.root) == window.shortcuts
    window.frame_list.setCurrentRow(0)
    QTest.keyClick(window.frame_list, Qt.Key.Key_N)
    assert window.frame_list.currentRow() == 1
    # Frame shortcuts must not execute while typing in a numeric field.
    QTest.keyClick(window.max_bridge_frames, Qt.Key.Key_Left)
    assert window.frame_list.currentRow() == 1
    accepted = []
    monkeypatch.setattr(window, "accept_frame", lambda: accepted.append(True))
    QTest.keyClick(window.frame_list, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
    assert accepted == [True]
    triggered = []
    window.action_save.triggered.connect(lambda: triggered.append(True))
    window.activateWindow()
    QTest.qWait(30)
    QTest.keyClick(window.frame_list, Qt.Key.Key_S,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert triggered == [True]
    before = (window.root / ".workbench-shortcuts.json").read_bytes()
    def cancel(dialog):
        dialog.restore_defaults()
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(ShortcutSettingsDialog, "exec", cancel)
    window.show_shortcut_settings()
    assert (window.root / ".workbench-shortcuts.json").read_bytes() == before
    reopened = MainWindow(window.root)
    try:
        assert reopened.shortcuts == window.shortcuts
        assert reopened.action_save.shortcut() == QKeySequence("Ctrl+Shift+S")
    finally:
        reopened.close()
    assert not window.errors, window.errors


def test_shortcut_conflicts_defaults_and_invalid_file(application, tmp_path):
    dialog = ShortcutSettingsDialog(DEFAULT_SHORTCUTS)
    dialog.editors["next_frame"].setKeySequence(QKeySequence("Ctrl+S"))
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "相同" in dialog.error_label.text()
    dialog.restore_defaults()
    dialog.accept()
    assert dialog.values == DEFAULT_SHORTCUTS
    assert dialog.result() == QDialog.DialogCode.Accepted
    disabled = {**DEFAULT_SHORTCUTS, "next_frame": ""}
    assert save_shortcuts(tmp_path, disabled)["next_frame"] == ""
    assert load_shortcuts(tmp_path)["next_frame"] == ""
    with pytest.raises(ValueError):
        validate_shortcuts({**DEFAULT_SHORTCUTS, "next_frame": "Enter"})
    (tmp_path / ".workbench-shortcuts.json").write_text("invalid json", encoding="utf-8")
    assert load_shortcuts(tmp_path) == DEFAULT_SHORTCUTS


def test_async_trial_accept_reopen_and_view_modes(window):
    window.frame_list.setCurrentRow(1)
    window.start_registration(False)
    wait_until(lambda: not any(j["kind"] == "registration" for j in window.jobs.values()))
    assert not window.errors, window.errors
    assert window.frame.status == "pending" and window.group.candidate(window.frame)
    for mode in ["side", "checker", "edge", "flash", "overlay", "source"]:
        window.view_mode.setCurrentIndex(window.view_mode.findData(mode))
        QApplication.processEvents()
        assert not window.errors
    QTest.keyClick(window.frame_list, Qt.Key.Key_Return)
    assert window.frame.status == "accepted" and window.frame.locked
    wait_until(lambda: window.region is not None)
    assert window.export_button.isEnabled()
    saved = Project.load(window.project.root)
    assert saved.groups[0].frames[1].locked


def test_smart_buttons_settings_and_saved_recommendation(window):
    window.frame_list.setCurrentRow(1)
    window.smart_options_toggle.setChecked(True)
    window.smart_search_radius.setValue(65)
    window.smart_ignore_annotation.setChecked(False)
    QTest.mouseClick(window.smart_selected_button, Qt.MouseButton.LeftButton)
    wait_until(lambda: not any(j["kind"] == "registration" for j in window.jobs.values()))
    assert not window.errors, window.errors
    assert "智能配准完成" in window.trial_status.text()
    assert window.frame.status == "pending" and not window.frame.locked
    assert window.group.candidate(window.frame)
    assert window.group.smart_options == {"search_radius": 65, "ignore_annotation": False}
    saved = Project.load(window.project.root)
    assert saved.groups[0].smart_options == window.group.smart_options
    assert saved.groups[0].candidate(saved.groups[0].frames[1])
    window.accept_frame()
    assert window.frame.status == "accepted" and window.frame.locked


def test_smart_option_change_rejects_old_background_result(window, monkeypatch):
    from thinreg.smart import SmartRegistrationEngine
    started, release = Event(), Event()
    def register(engine, group, ids, parameters, options):
        started.set()
        release.wait(5)
        return {"candidates": [], "failures": {}, "recommendations": {}}
    monkeypatch.setattr(SmartRegistrationEngine, "register_smart", register)
    window.frame_list.setCurrentRow(1)
    window.start_registration(False, smart=True)
    wait_until(started.is_set)
    window.smart_search_radius.setValue(80)
    release.set()
    wait_until(lambda: not window.jobs)
    assert "智能配准完成" not in window.trial_status.text()
    assert "停止" in window.smart_status.text()
    assert window.group.candidate(window.frame) is None
    assert not window.errors


def test_retrial_commits_typed_bridge_limit_and_keeps_previous_candidate(window):
    window.frame_list.setCurrentRow(1)
    window.auto_bridge.setChecked(True)
    window.start_registration(False)
    wait_until(lambda: not any(j["kind"] == "registration" for j in window.jobs.values()))
    previous = window.frame.active_candidate
    assert window.group.candidate(window.frame).parameters["max_bridge_frames"] == 2
    window.settings_tabs.setCurrentIndex(1)
    spin = window.max_bridge_frames
    spin.setKeyboardTracking(False)
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, "10")
    # Trigger while text is still being edited, with no Enter or focus loss.
    window.start_registration(False)
    assert window.group.parameters.max_bridge_frames == 10
    assert "中间帧上限 10 张" in window.trial_status.text()
    wait_until(lambda: not any(j["kind"] == "registration" for j in window.jobs.values()))
    assert window.frame.active_candidate != previous
    assert any(c.id == previous for c in window.group.candidates)
    assert window.group.candidate(window.frame).parameters["max_bridge_frames"] == 10
    assert "试配完成" in window.trial_status.text()
    assert "中间帧上限 10 张" in window.trial_status.text()
    assert not window.errors, window.errors


def test_retrial_replaces_running_job_without_old_status_overwrite(window, monkeypatch):
    started, release = Event(), Event()
    calls = []

    def register(engine, group, ids, parameters):
        calls.append(parameters.max_bridge_frames)
        if parameters.max_bridge_frames == 2:
            started.set()
            release.wait(5)
            engine.progress("旧任务进度")
        return {"candidates": [], "failures": {}, "cache_stats": {}}

    monkeypatch.setattr(RegistrationEngine, "register", register)
    window.frame_list.setCurrentRow(1)
    window.auto_bridge.setChecked(True)
    window.start_registration(False)
    wait_until(started.is_set)
    window.max_bridge_frames.setValue(10)
    window.start_registration(False)
    release.set()
    wait_until(lambda: not window.jobs)
    assert sorted(calls) == [2, 10]
    assert "试配完成" in window.trial_status.text()
    assert "中间帧上限 10 张" in window.trial_status.text()
    assert not window.errors, window.errors


def test_region_draw_and_undo(window):
    window.frame_list.setCurrentRow(1)
    window.set_tool("crop")
    view = window.comparison.left
    QApplication.processEvents()
    a = view.mapFromScene(20, 25)
    b = view.mapFromScene(270, 220)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(view.viewport(), b)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=b)
    assert window.frame.crop is not None
    assert abs(window.frame.crop[0]-20) <= 2
    assert abs(window.frame.crop[1]-25) <= 2
    window.undo()
    assert window.frame.crop is None
    window.region_created("ignore_rect", [[200, 200], [250, 200], [250, 240], [200, 240]])
    assert len(window.frame.ignores) == 1
    window.apply_regions_group()
    assert all(len(f.ignores) == 1 for f in window.group.frames)


def test_stale_worker_does_not_overwrite_newer_state(window):
    callbacks = []
    def work(cancel, progress):
        time.sleep(.15)
        return "old result"
    window.start_job("test", work, lambda result: callbacks.append(result))
    window.change()
    window.project.name = "newer state"
    window.commit()
    wait_until(lambda: not window.jobs)
    assert not callbacks and window.project.name == "newer state"


@pytest.fixture
def delete_dialog(monkeypatch):
    dialogs = []
    def answer(dialog):
        assert dialog.objectName() == "deleteFramesDialog"
        assert dialog.defaultButton().text() == "取消"
        dialogs.append(dialog)
        next(button for button in dialog.buttons()
             if dialog.buttonRole(button) == QMessageBox.ButtonRole.AcceptRole).click()
        return 0
    monkeypatch.setattr(QMessageBox, "exec", answer)
    return dialogs


def add_list_frames(window, count=2):
    source = Path(window.group.frames[0].path)
    paths = []
    for i in range(count):
        path = source.with_name(f"sample_{i+4}.png")
        path.write_bytes(source.read_bytes())
        paths.append(str(path))
    imported, errors = window.project.import_files(paths)
    assert imported == count and not errors
    window.refresh_all()


def test_delete_key_removes_locked_frame_saves_and_undo_restores(window, delete_dialog):
    window.frame_list.setCurrentRow(1)
    frame = window.frame
    result = RegistrationEngine(window.project.root / "cache").register(window.group, [frame.id], window.group.parameters)
    window.group.add_candidates(result["candidates"])
    window.group.accept(frame.id)
    window.refresh_all()
    exported = window.root / "previous-export.png"
    exported.write_bytes(b"keep existing export")
    window.project.exports.append({"group_id": window.group_id, "path": str(exported.parent)})
    before = window.project.to_dict()
    original = Path(frame.path).read_bytes()
    undo_count = len(window.undo_stack)
    window.frame_list.setFocus()
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert len(delete_dialog) == 1
    assert "已锁定" in delete_dialog[0].informativeText()
    assert window.frame_list.count() == 1
    assert not window.group.candidates
    assert len(window.undo_stack) == undo_count + 1
    assert str(Path(frame.path)) not in window.watcher.files()
    assert Project.load(window.project.root).to_dict() == window.project.to_dict()
    assert Path(frame.path).read_bytes() == original
    assert exported.read_bytes() == b"keep existing export"
    window.activateWindow()
    QTest.qWait(30)
    QTest.keyClick(window.frame_list, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.project.to_dict() == before
    assert str(Path(frame.path)) in window.watcher.files()
    assert not window.errors, window.errors


def test_batch_delete_ctrl_selection_and_next_row(window, delete_dialog):
    add_list_frames(window)
    frames = list(window.group.frames)
    before = window.project.to_dict()
    def click(row, modifiers=Qt.KeyboardModifier.NoModifier):
        QTest.mouseClick(window.frame_list.viewport(), Qt.MouseButton.LeftButton, modifiers,
                         window.frame_list.visualItemRect(window.frame_list.item(row)).center())
    click(1)
    click(2, Qt.KeyboardModifier.ControlModifier)
    assert set(window.selected_ids()) == {frames[1].id, frames[2].id}
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert [frame.id for frame in window.group.frames] == [frames[0].id, frames[3].id]
    assert window.frame_id == frames[3].id
    assert window.selected_ids() == [frames[3].id]
    assert "2 张" in delete_dialog[0].text()
    assert len(window.undo_stack) == 1
    window.undo()
    assert window.project.to_dict() == before
    assert not window.errors, window.errors


@pytest.mark.parametrize("selected_target", [True, False])
def test_right_click_delete_preserves_multi_selection_or_targets_clicked_image(window, delete_dialog,
                                                                             selected_target):
    add_list_frames(window)
    frames = list(window.group.frames)
    for row, modifier in ((1, Qt.KeyboardModifier.NoModifier), (2, Qt.KeyboardModifier.ControlModifier)):
        QTest.mouseClick(window.frame_list.viewport(), Qt.MouseButton.LeftButton, modifier,
                         window.frame_list.visualItemRect(window.frame_list.item(row)).center())
    row = 2 if selected_target else 3
    expected = {frames[1].id, frames[2].id} if selected_target else {frames[3].id}
    point = window.frame_list.visualItemRect(window.frame_list.item(row)).center()
    observed = {}
    def choose():
        menu = QApplication.activePopupWidget()
        observed["selected"] = set(window.selected_ids())
        observed["current"] = window.frame_id
        action = menu.actions()[-1]
        observed["shortcut"], observed["text"] = action.shortcut(), action.text()
        menu.close()
        action.trigger()
    QTest.mouseClick(window.frame_list.viewport(), Qt.MouseButton.RightButton, pos=point)
    QTimer.singleShot(0, choose)
    window.frame_menu(point)
    assert observed["selected"] == expected
    assert observed["current"] == frames[row].id
    assert observed["shortcut"] == QKeySequence("Del")
    assert f"{len(expected)} 张" in observed["text"]
    assert not expected.intersection(frame.id for frame in window.group.frames)
    assert window.frame_list.count() == 4 - len(expected)
    assert len(delete_dialog) == 1
    assert not window.errors, window.errors


def test_delete_cancel_empty_selection_and_text_field_are_safe(window, monkeypatch):
    before = window.project.to_dict()
    window.frame_list.setCurrentRow(1)
    dialogs = []
    def cancel(dialog):
        dialogs.append(dialog)
        dialog.defaultButton().click()
        return 0
    monkeypatch.setattr(QMessageBox, "exec", cancel)
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert len(dialogs) == 1
    window.frame_list.clearSelection()
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert len(dialogs) == 1
    window.frame_list.setCurrentRow(1)
    QTest.keyClick(window.max_bridge_frames.lineEdit(), Qt.Key.Key_Delete)
    QTest.keyClick(window.comparison.left, Qt.Key.Key_Delete)
    assert len(dialogs) == 1
    monkeypatch.setattr(QMenu, "exec", lambda *args: pytest.fail("Blank list area must not open an image menu"))
    window.frame_menu(QPoint(5, window.frame_list.viewport().height()-5))
    assert window.project.to_dict() == before
    assert not window.undo_stack
    assert not window.errors, window.errors


def test_delete_reference_prompts_replacement_and_invalidates_results(window, delete_dialog):
    add_list_frames(window, 1)
    group = window.group
    result = RegistrationEngine(window.project.root / "cache").register(group, [group.frames[2].id], group.parameters)
    group.add_candidates(result["candidates"])
    group.accept(group.frames[2].id)
    before = window.project.to_dict()
    old_reference = group.reference_id
    replacement = group.frames[1]
    window.frame_list.setCurrentRow(0)
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert replacement.name in delete_dialog[0].informativeText()
    assert group.reference_id == replacement.id
    assert group.reference.locked and group.reference.status == "reference"
    assert group.frames[1].status == "stale" and not group.frames[1].locked
    assert all(not group.current(candidate) for candidate in group.candidates)
    assert old_reference not in {frame.id for frame in group.frames}
    assert not window.export_button.isEnabled()
    window.undo()
    assert window.project.to_dict() == before
    assert not window.errors, window.errors


def test_delete_intermediate_frame_invalidates_only_dependent_result(window, delete_dialog):
    add_list_frames(window)
    group = window.group
    reference, bridge, dependent, independent = group.frames
    result = RegistrationEngine(window.project.root / "cache").register(group, [dependent.id, independent.id], group.parameters)
    group.add_candidates(result["candidates"])
    candidate = group.candidate(dependent)
    candidate.path = [dependent.id, bridge.id, reference.id]
    candidate.basis[bridge.id] = bridge.basis()
    group.accept(dependent.id)
    group.accept(independent.id)
    window.refresh_all()
    QTest.mouseClick(window.frame_list.viewport(), Qt.MouseButton.LeftButton,
                     pos=window.frame_list.visualItemRect(window.frame_list.item(1)).center())
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert dependent.status == "stale" and not dependent.locked
    assert not group.current(candidate)
    assert independent.status == "accepted" and independent.locked
    assert group.current(group.candidate(independent))
    assert not window.errors, window.errors


@pytest.mark.parametrize("other_group", [False, True])
def test_delete_all_removes_empty_group_can_undo_and_import(window, delete_dialog, other_group):
    originals = {frame.path: Path(frame.path).read_bytes() for frame in window.group.frames}
    if other_group:
        other = copy.deepcopy(window.group)
        other.id, other.name = "other-group", "other"
        window.project.groups.append(other)
    before = window.project.to_dict()
    window.frame_list.setFocus()
    QTest.keyClick(window.frame_list, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert len(window.project.groups) == int(other_group)
    assert "本组将一并移除" in delete_dialog[0].informativeText()
    if other_group:
        assert window.group_id == other.id
        assert window.group == other
    else:
        assert window.frame_id is None and window.frame_list.count() == 0
        assert window.watcher.files() == []
    assert Project.load(window.project.root).to_dict() == window.project.to_dict()
    window.undo()
    assert window.project.to_dict() == before
    assert all(Path(path).read_bytes() == data for path, data in originals.items())
    assert not window.errors, window.errors


def test_delete_protects_export_and_discards_old_worker_result(window, delete_dialog):
    window.frame_list.setCurrentRow(1)
    callbacks = []
    window.start_job("export", lambda cancel, progress: cancel.wait(2), callbacks.append)
    before = window.project.to_dict()
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert not delete_dialog
    assert window.project.to_dict() == before and not window.undo_stack
    assert "导出" in window.errors[-1]
    window.cancel_jobs()
    wait_until(lambda: not window.jobs)
    callbacks.clear()
    window.start_job("registration", lambda cancel, progress: cancel.wait(2), callbacks.append)
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    wait_until(lambda: not window.jobs)
    assert not callbacks
    assert window.frame_list.count() == 1


def test_delete_shortcut_can_be_customized_and_disabled(window, delete_dialog):
    window.frame_list.setCurrentRow(1)
    window.shortcuts = save_shortcuts(window.root, {**window.shortcuts, "delete_frames": "Ctrl+D"})
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert not delete_dialog
    QTest.keyClick(window.frame_list, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert len(delete_dialog) == 1 and window.frame_list.count() == 1
    window.undo()
    window.shortcuts["delete_frames"] = ""
    QTest.keyClick(window.frame_list, Qt.Key.Key_Delete)
    assert len(delete_dialog) == 1 and window.frame_list.count() == 2
    assert not window.errors, window.errors


def test_history_browsing_does_not_replace_locked_candidate(window):
    window.frame_list.setCurrentRow(1)
    result = RegistrationEngine(window.project.root / "cache").register(window.group, [window.frame_id], window.group.parameters)
    window.group.add_candidates(result["candidates"])
    original = window.group.candidate(window.frame)
    other = copy.deepcopy(original)
    other.id = "other-history"
    window.group.candidates.append(other)
    window.group.accept(window.frame_id)
    window.refresh_all()
    window.history.selectRow(0)
    assert window.candidate.id == other.id
    assert window.frame.active_candidate == original.id and window.frame.locked
    window.use_candidate()
    assert window.frame.active_candidate == original.id
    assert any("锁定" in error for error in window.errors)


def test_bulk_accept_preserves_manual_choices_ignores_history_and_undoes_once(window):
    group = window.group
    frame = group.frames[1]
    result = RegistrationEngine(window.project.root / "cache").register(group, [frame.id], group.parameters)
    group.add_candidates(result["candidates"])
    default = group.candidate(frame)
    other_group = copy.deepcopy(group)
    other_group.id = "other-group"
    other_group_before = copy.deepcopy(other_group)
    window.project.groups.append(other_group)

    manual_frame = copy.deepcopy(frame)
    manual_frame.id = "manual-frame"
    manual_default = copy.deepcopy(default)
    manual_default.id, manual_default.frame_id = "manual-default", manual_frame.id
    manual_default.path = [manual_frame.id, group.reference_id]
    manual_default.basis = {manual_frame.id: manual_frame.basis(), group.reference_id: group.reference.basis()}
    manual_frame.active_candidate = manual_default.id
    group.frames.append(manual_frame)
    group.candidates.append(manual_default)
    manual = nudge_candidate(group, manual_frame, 3, -2, 0)
    group.add_candidates([manual])
    group.accept(manual_frame.id)
    locked_before = copy.deepcopy(manual_frame)

    preview = copy.deepcopy(default)
    preview.id = "preview-only"
    preview.matrix[0][2] += 7
    group.candidates.append(preview)
    window.refresh_all()
    window.frame_list.setCurrentRow(1)
    window.history.selectRow(0)
    assert window.candidate.id == preview.id
    assert frame.active_candidate == default.id
    assert window.accept_all_button.isEnabled()
    before = window.project.to_dict()
    undo_count = len(window.undo_stack)
    window.settings_tabs.setCurrentIndex(2)
    window.workflow_scrolls[2].ensureWidgetVisible(window.accept_all_button)
    QTest.mouseClick(window.accept_all_button, Qt.MouseButton.LeftButton)
    assert frame.status == "accepted" and frame.locked
    assert frame.active_candidate == default.id
    assert manual_frame == locked_before
    assert window.project.groups[1] == other_group_before
    assert len(window.undo_stack) == undo_count + 1
    assert not window.accept_all_button.isEnabled()
    wait_until(lambda: window.region is not None)
    assert window.export_button.isEnabled()
    saved = Project.load(window.project.root)
    assert saved.groups[0].frames[1].active_candidate == default.id
    assert saved.groups[0].frames[1].locked
    assert saved.groups[0].frames[2].active_candidate == manual.id
    assert not saved.groups[1].frames[1].locked

    window.accept_all_frames()  # Repeated clicks create no extra undo entry.
    assert len(window.undo_stack) == undo_count + 1
    window.undo()
    assert window.project.to_dict() == before
    assert not window.errors, window.errors


@pytest.mark.parametrize("condition", ["problem", "stale", "failed", "unprocessed", "source-error",
                                       "missing-candidate", "outdated-candidate", "excluded"])
def test_bulk_accept_keeps_unresolved_frames_and_accepts_remaining_defaults(window, condition):
    group = window.group
    frame = group.frames[1]
    result = RegistrationEngine(window.project.root / "cache").register(group, [frame.id], group.parameters)
    group.add_candidates(result["candidates"])
    candidate = group.candidate(frame)
    ready = copy.deepcopy(frame)
    ready.id = "ready-frame"
    ready_candidate = copy.deepcopy(candidate)
    ready_candidate.id, ready_candidate.frame_id = "ready-candidate", ready.id
    ready_candidate.path = [ready.id, group.reference_id]
    ready_candidate.basis = {ready.id: ready.basis(), group.reference_id: group.reference.basis()}
    ready.active_candidate = ready_candidate.id
    group.frames.append(ready)
    group.candidates.append(ready_candidate)
    if condition in {"problem", "stale", "failed", "unprocessed"}:
        frame.status = condition
        frame.note = "Needs individual review"
    elif condition == "source-error":
        frame.source_error = "Source unavailable"
    elif condition == "missing-candidate":
        frame.active_candidate = None
    elif condition == "outdated-candidate":
        candidate.basis[frame.id] = "old-basis"
    else:
        frame.included = False
        frame.exclusion_reason = "Excluded by user"
    untouched = copy.deepcopy(frame)
    reference_before = copy.deepcopy(group.reference)
    window.refresh_all()
    window.accept_all_frames()
    assert frame == untouched
    assert group.reference == reference_before
    assert ready.status == "accepted" and ready.locked
    assert ready.active_candidate == ready_candidate.id
    assert not window.accept_all_button.isEnabled()
    if condition != "excluded":
        assert "仍需单独处理 1 张" in window.accept_all_hint.text()
        wait_until(lambda: window.region is not None)
        assert not window.export_button.isEnabled()
    saved = Project.load(window.project.root, verify=False)
    assert saved.groups[0].frames[1] == untouched
    assert saved.groups[0].frames[2].locked
    assert not window.errors, window.errors


@pytest.mark.parametrize("kind", ["registration", "export"])
def test_bulk_accept_waits_for_running_trial_or_export(window, kind):
    frame = window.group.frames[1]
    result = RegistrationEngine(window.project.root / "cache").register(window.group, [frame.id], window.group.parameters)
    window.group.add_candidates(result["candidates"])
    window.refresh_all()
    assert window.accept_all_button.isEnabled()
    window.start_job(kind, lambda cancel, progress: cancel.wait(2), lambda result: None)
    assert not window.accept_all_button.isEnabled()
    before = window.project.to_dict()
    undo_count = len(window.undo_stack)
    window.accept_all_frames()
    assert window.project.to_dict() == before
    assert len(window.undo_stack) == undo_count
    assert "请等待试配或导出结束" in window.errors[-1]
    window.cancel_jobs()
    wait_until(lambda: not window.jobs)
    assert window.accept_all_button.isEnabled()


def test_manual_dialog_keeps_original_coordinates(application, image_group):
    project, group, matrix = image_group
    dialog = ManualPointsDialog(group, group.frames[1], group.parameters, project.root / "cache")
    dialog.show()
    for point in [[50, 50], [260, 50], [260, 200], [50, 200]]:
        target = project_points([point], matrix)[0]
        dialog.source_clicked(*point)
        dialog.target_clicked(*target)
    assert len(dialog.points) == 4
    assert dialog.estimate()
    dialog.kind.setCurrentIndex(dialog.kind.findData("check"))
    # The left view is now aligned; convert the click back to source-original pixels.
    original = [140., 130.]
    display = project_points([original], matrix)[0]
    dialog.source_clicked(*display)
    dialog.target_clicked(*display)
    assert np.allclose(dialog.points[-1]["source"], original, atol=1e-4)
    assert dialog.estimate()
    assert dialog.result_candidate.quality["check_max_error"] < .001
    dialog.close()


def test_trial_parameters_survive_region_edits(window):
    window.contrast.setValue(.015)
    window.ratio.setValue(.80)
    window.frame_list.setCurrentRow(1)
    window.region_created("ignore_rect", [[0, 0], [20, 0], [20, 20], [0, 20]])
    assert window.contrast.value() == .015
    assert window.ratio.value() == .8
    assert window.project.groups[0].parameters.contrast == .015


def test_automatic_result_can_be_checked_without_manual_fit_points(application, image_group):
    project, group, truth = image_group
    frame = group.frames[1]
    result = RegistrationEngine(project.root / "cache").register(group, [frame.id], group.parameters)
    group.add_candidates(result["candidates"])
    previous = group.candidate(frame)
    dialog = ManualPointsDialog(group, frame, group.parameters, project.root / "cache")
    dialog.show()
    dialog.kind.setCurrentIndex(dialog.kind.findData("check"))
    source = [[80., 80.], [220., 160.]]
    for point in source:
        displayed = project_points([point], np.asarray(previous.matrix))[0]
        target = project_points([point], truth)[0]
        dialog.source_clicked(*displayed)
        dialog.target_clicked(*target)
    assert dialog.estimate()
    assert dialog.result_candidate.method == "checked"
    assert dialog.result_candidate.matrix == previous.matrix
    assert dialog.result_candidate.quality["check_count"] == 2
    dialog.close()


def test_gui_export_publishes_and_records_completed_run(window, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    window.frame_list.setCurrentRow(1)
    window.start_registration(False)
    wait_until(lambda: not any(j["kind"] == "registration" for j in window.jobs.values()))
    window.settings_tabs.setCurrentIndex(2)
    window.workflow_scrolls[2].ensureWidgetVisible(window.accept_all_button)
    QTest.mouseClick(window.accept_all_button, Qt.MouseButton.LeftButton)
    wait_until(lambda: window.region is not None)
    assert window.export_button.isEnabled()
    window.start_export()
    wait_until(lambda: bool(window.project.exports))
    assert not window.errors, window.errors
    run = window.project.exports[-1]
    assert (Path(run["path"]) / "transforms.json").is_file()
    reopened = Project.load(window.project.root)
    assert reopened.exports[-1]["run_id"] == run["run_id"]
    assert reopened.groups[0].frames[1].locked
