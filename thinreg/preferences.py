"""Workspace preferences that persist independently of registration projects."""
from pathlib import Path
import json


class WorkspacePreferences:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / ".workbench-state.json"
        try:
            values = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            values = {}
        self.values = values if isinstance(values, dict) else {}
        if not isinstance(self.values.get("dialog_paths"), dict):
            self.values["dialog_paths"] = {}

    @property
    def last_project(self) -> str:
        value = self.values.get("last_project", "")
        return value if isinstance(value, str) else ""

    def directory(self, kind: str, default: str | Path) -> str:
        for value in (self.values["dialog_paths"].get(kind), default, self.root, Path.home()):
            if not isinstance(value, (str, Path)) or not str(value):
                continue
            try:
                directory = Path(value).expanduser()
                for candidate in (directory, *directory.parents):
                    if candidate.is_dir():
                        return str(candidate.resolve())
            except (OSError, ValueError):
                continue
        return str(self.root)

    def remember_directory(self, kind: str, directory: str | Path) -> None:
        self.values["dialog_paths"][kind] = str(Path(directory).resolve())
        self.save()

    def remember_project(self, directory: str | Path) -> None:
        directory = Path(directory).resolve()
        self.values["last_project"] = str(directory)
        self.remember_directory("projects", directory.parent)

    def save(self) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(self.values, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.path)
        except OSError:
            # An unwritable preferences file must not prevent importing or opening a project.
            pass
