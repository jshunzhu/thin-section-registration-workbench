from __future__ import annotations

from threading import Event
import traceback

from PySide6.QtCore import QObject, QRunnable, Signal, Slot


class TaskSignals(QObject):
    progress = Signal(str)
    finished = Signal(object, object)


class Task(QRunnable):
    def __init__(self, function, cancel: Event):
        super().__init__()
        self.function = function
        self.cancel = cancel
        self.signals = TaskSignals()

    @Slot()
    def run(self):
        try:
            result = self.function(self.cancel, self.signals.progress.emit)
            self.signals.finished.emit(result, None)
        except Exception as exc:
            self.signals.finished.emit(None, (exc, traceback.format_exc()))
