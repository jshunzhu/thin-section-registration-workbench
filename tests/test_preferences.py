from pathlib import Path
import json

import pytest

from thinreg.preferences import WorkspacePreferences


def test_path_preferences_preserve_legacy_project_and_other_settings(tmp_path):
    image_dir = tmp_path / "原图 with spaces"
    output_dir = tmp_path / "输出 with spaces"
    project_dir = tmp_path / "项目" / "new.irproj"
    for directory in (image_dir, output_dir, project_dir):
        directory.mkdir(parents=True)
    path = tmp_path / ".workbench-state.json"
    path.write_text(json.dumps({"last_project": "previous.irproj", "other_setting": True}), encoding="utf-8")
    preferences = WorkspacePreferences(tmp_path)
    assert preferences.last_project == "previous.irproj"
    preferences.remember_directory("images", image_dir)
    preferences.remember_directory("output", output_dir)
    preferences.remember_project(project_dir)
    reopened = WorkspacePreferences(tmp_path)
    assert reopened.last_project == str(project_dir)
    assert reopened.directory("images", tmp_path) == str(image_dir)
    assert reopened.directory("output", tmp_path) == str(output_dir)
    assert reopened.directory("projects", tmp_path) == str(project_dir.parent)
    assert json.loads(path.read_text("utf-8"))["other_setting"] is True


def test_missing_remembered_directory_returns_to_existing_parent(tmp_path):
    parent = tmp_path / "数据"
    parent.mkdir()
    preferences = WorkspacePreferences(tmp_path)
    preferences.remember_directory("images", parent / "removed" / "nested")
    reopened = WorkspacePreferences(tmp_path)
    assert reopened.directory("images", tmp_path) == str(parent)


@pytest.mark.parametrize("contents", ["invalid json", "[]", '{"dialog_paths": []}',
                                     '{"dialog_paths": {"images": 42}, "last_project": null}'])
def test_invalid_preferences_fall_back_without_breaking_path_selection(tmp_path, contents):
    path = tmp_path / ".workbench-state.json"
    path.write_text(contents, encoding="utf-8")
    preferences = WorkspacePreferences(tmp_path)
    assert preferences.directory("images", tmp_path) == str(tmp_path)
    preferences.remember_directory("images", tmp_path)
    assert WorkspacePreferences(tmp_path).directory("images", tmp_path) == str(tmp_path)


def test_unwritable_preferences_do_not_block_session_choices(tmp_path):
    (tmp_path / ".workbench-state.json").mkdir()
    preferences = WorkspacePreferences(tmp_path)
    preferences.remember_directory("images", tmp_path)
    preferences.remember_project(tmp_path / "demo.irproj")
    assert preferences.last_project == str(tmp_path / "demo.irproj")
    assert preferences.directory("images", Path.home()) == str(tmp_path)
