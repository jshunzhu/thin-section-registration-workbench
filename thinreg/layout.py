"""Small responsive widgets for resizable workbench columns."""
from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtWidgets import QBoxLayout, QLayout, QListWidget, QSizePolicy, QSplitter, QWidget


class FrameList(QListWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        size = QSize(44, 36) if self.width() < 220 else QSize(66, 52)
        if size != self.iconSize():
            self.setIconSize(size)
        self.doItemsLayout()


class AdaptiveRow(QWidget):
    """Keep controls side by side when they fit, otherwise stack them."""

    def __init__(self, *widgets):
        super().__init__()
        self.widgets = widgets
        self.row = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(6)
        self.row.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        for widget in widgets:
            self.row.addWidget(widget)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setSizePolicy(policy)
        self.setFixedHeight(self.heightForWidth(self.width()))

    def natural_width(self):
        return sum(widget.sizeHint().width() for widget in self.widgets) + 6 * (len(self.widgets) - 1)

    def minimumSizeHint(self):
        return QSize(max(widget.minimumSizeHint().width() for widget in self.widgets),
                     max(widget.sizeHint().height() for widget in self.widgets))

    def sizeHint(self):
        return QSize(self.natural_width(), self.heightForWidth(self.width()))

    def heightForWidth(self, width):
        if width < self.natural_width():
            return sum(widget.sizeHint().height() for widget in self.widgets) + 6 * (len(self.widgets) - 1)
        return max(widget.sizeHint().height() for widget in self.widgets)

    def resizeEvent(self, event):
        self.arrange()
        super().resizeEvent(event)

    def event(self, event):
        result = super().event(event)
        if hasattr(self, "row") and event.type() in {QEvent.Type.LayoutRequest, QEvent.Type.Polish,
                                                    QEvent.Type.StyleChange, QEvent.Type.FontChange}:
            QTimer.singleShot(0, self.arrange)
        return result

    def arrange(self):
        direction = (QBoxLayout.Direction.TopToBottom if self.width() < self.natural_width()
                     else QBoxLayout.Direction.LeftToRight)
        changed = False
        if self.row.direction() != direction:
            self.row.setDirection(direction)
            changed = True
        height = self.heightForWidth(self.width())
        if self.height() != height:
            self.setFixedHeight(height)
            changed = True
        if changed:
            self.updateGeometry()


class ColumnSplitter(QSplitter):
    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setObjectName("workspaceSplitter")
        self.setHandleWidth(10)
        self.setChildrenCollapsible(False)

    def createHandle(self):
        handle = super().createHandle()
        handle.setCursor(Qt.CursorShape.SplitHCursor)
        handle.setToolTip("左右拖动，调整相邻区域的宽度")
        return handle
