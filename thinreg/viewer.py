from __future__ import annotations

import math
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QBoxLayout, QGraphicsPathItem, QGraphicsScene, QGraphicsView, QLabel, QSizePolicy, QVBoxLayout, QWidget


def pixmap_from_bgr(image: np.ndarray) -> QPixmap:
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    if image.ndim == 2:
        qimage = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_Grayscale8).copy()
    else:
        qimage = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888).copy()
    return QPixmap.fromImage(qimage)


class ImageView(QGraphicsView):
    regionCreated = Signal(str, object)
    pointClicked = Signal(float, float)
    viewChanged = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.pixmap_item = self.scene().addPixmap(QPixmap())
        self.setBackgroundBrush(QColor("#1a202c"))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(100, 100)
        self.auto_fit = True
        self.tool = "pan"
        self.image_shape = (0, 0)
        self.start_point = None
        self.polygon = []
        self.rubber = None
        self.annotations = []
        self.space_down = False
        self.pan_position = None
        self.syncing = False
        self.first_shown = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self.first_shown:
            self.first_shown = True
            QTimer.singleShot(50, self.fit_image)

    def set_image(self, image: np.ndarray, fit: bool = False) -> None:
        old_shape = self.image_shape
        self.image_shape = image.shape[:2]
        self.pixmap_item.setPixmap(pixmap_from_bgr(image))
        self.scene().setSceneRect(0, 0, image.shape[1], image.shape[0])
        if fit or old_shape != self.image_shape:
            self.fit_image()

    def fit_image(self) -> None:
        self.auto_fit = True
        if self.image_shape[0]:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.emit_view()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            QTimer.singleShot(0, self.fit_image)

    def set_tool(self, tool: str) -> None:
        self.cancel_drawing()
        self.tool = tool
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if tool == "pan" else QGraphicsView.DragMode.NoDrag)
        self.setCursor(Qt.CursorShape.ArrowCursor if tool == "pan" else Qt.CursorShape.CrossCursor)

    def clear_annotations(self) -> None:
        for item in self.annotations:
            if item.scene():
                self.scene().removeItem(item)
        self.annotations = []

    def add_polygon(self, polygon, color="#fb923c", dashed=False) -> None:
        if not polygon:
            return
        path = QPainterPath(QPointF(*polygon[0]))
        for point in polygon[1:]:
            path.lineTo(QPointF(*point))
        path.closeSubpath()
        pen = QPen(QColor(color), 1.5)
        pen.setCosmetic(True)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        item = self.scene().addPath(path, pen)
        item.setZValue(2)
        self.annotations.append(item)

    def add_point(self, x, y, label, color="#34d399") -> None:
        pen = QPen(QColor(color), 1.8)
        pen.setCosmetic(True)
        marker = self.scene().addEllipse(x-3, y-3, 6, 6, pen)
        marker.setZValue(3)
        text = self.scene().addSimpleText(str(label))
        text.setBrush(QColor(color))
        text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
        text.setPos(x+4, y+2)
        text.setZValue(3)
        self.annotations.extend([marker, text])

    def add_line(self, start, end, color="#facc15") -> None:
        pen = QPen(QColor(color), 1.)
        pen.setCosmetic(True)
        item = self.scene().addLine(*start, *end, pen)
        item.setZValue(2)
        self.annotations.append(item)

    def emit_view(self):
        if not self.syncing and self.isVisible():
            self.viewChanged.emit(self.transform(), self.mapToScene(self.viewport().rect().center()))

    def sync_view(self, transform, center):
        self.syncing = True
        self.setTransform(transform)
        self.centerOn(center)
        self.syncing = False

    def wheelEvent(self, event):
        self.auto_fit = False
        current = self.transform().m11()
        scale = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        if .02 <= current * scale <= 40:
            self.scale(scale, scale)
            self.emit_view()
        event.accept()

    def scene_position(self, event):
        point = self.mapToScene(event.position().toPoint())
        h, w = self.image_shape
        return QPointF(max(0., min(float(w-1), point.x())), max(0., min(float(h-1), point.y())))

    def mousePressEvent(self, event):
        if not self.image_shape[0]:
            return super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.MiddleButton or (self.space_down and event.button() == Qt.MouseButton.LeftButton):
            self.pan_position = event.position()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self.tool == "ignore_polygon":
            self.finish_polygon()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.tool != "pan":
            point = self.scene_position(event)
            if self.tool == "point":
                self.pointClicked.emit(point.x(), point.y())
            elif self.tool == "ignore_polygon":
                self.polygon.append([point.x(), point.y()])
                self.update_rubber(point)
            else:
                self.start_point = point
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pan_position is not None:
            delta = event.position() - self.pan_position
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
            self.pan_position = event.position()
            self.emit_view()
            event.accept()
            return
        if self.start_point is not None or self.polygon:
            self.update_rubber(self.scene_position(event))
        super().mouseMoveEvent(event)
        if self.tool == "pan" and event.buttons() & Qt.MouseButton.LeftButton:
            self.emit_view()

    def mouseReleaseEvent(self, event):
        if self.pan_position is not None:
            self.pan_position = None
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.start_point is not None:
            end = self.scene_position(event)
            start = self.start_point
            x, y = math.floor(min(start.x(), end.x())), math.floor(min(start.y(), end.y()))
            right, bottom = math.ceil(max(start.x(), end.x())) + 1, math.ceil(max(start.y(), end.y())) + 1
            if right-x >= 3 and bottom-y >= 3:
                points = [x, y, right-x, bottom-y] if self.tool == "crop" else [[x, y], [right-1, y], [right-1, bottom-1], [x, bottom-1]]
                self.regionCreated.emit(self.tool, points)
            self.cancel_drawing()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        self.emit_view()

    def mouseDoubleClickEvent(self, event):
        if self.tool == "ignore_polygon":
            self.finish_polygon()
            event.accept()
        else:
            self.fit_image()
            super().mouseDoubleClickEvent(event)

    def update_rubber(self, point):
        if self.rubber is not None:
            self.scene().removeItem(self.rubber)
        if self.polygon:
            path = QPainterPath(QPointF(*self.polygon[0]))
            for vertex in self.polygon[1:]:
                path.lineTo(QPointF(*vertex))
            path.lineTo(point)
        elif self.start_point is not None:
            path = QPainterPath()
            path.addRect(QRectF(self.start_point, point).normalized())
        else:
            return
        pen = QPen(QColor("#38bdf8"), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self.rubber = self.scene().addPath(path, pen)
        self.rubber.setZValue(5)

    def finish_polygon(self):
        if len(self.polygon) >= 3:
            self.regionCreated.emit("ignore_polygon", self.polygon.copy())
        self.cancel_drawing()

    def cancel_drawing(self):
        self.start_point, self.polygon = None, []
        if self.rubber is not None and self.rubber.scene():
            self.scene().removeItem(self.rubber)
        self.rubber = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space_down = True
            event.accept()
        elif event.key() == Qt.Key.Key_Escape:
            self.cancel_drawing()
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space_down = False
            event.accept()
        else:
            super().keyReleaseEvent(event)


class ComparisonWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self.views_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.left, self.right = ImageView(), ImageView()
        self.left_label, self.right_label = QLabel("导入图像后开始"), QLabel("")
        for label, view in ((self.left_label, self.left), (self.right_label, self.right)):
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            box = QVBoxLayout()
            box.setContentsMargins(0, 0, 0, 0)
            box.addWidget(label)
            box.addWidget(view, 1)
            container = QWidget()
            container.setLayout(box)
            layout.addWidget(container, 1)
        self.right_container = self.right.parentWidget()
        self.right_container.hide()
        self.left.viewChanged.connect(self.right.sync_view)
        self.right.viewChanged.connect(self.left.sync_view)
        self.mode, self.alpha = "overlay", .5
        self.source = self.reference = self.warped = self.common = None
        self.source_name = self.reference_name = ""
        self.show_common = False
        self.flash_state = False
        self.timer = QTimer(self)
        self.timer.setInterval(450)
        self.timer.timeout.connect(self.flash)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.arrange_views()

    def arrange_views(self):
        direction = (QBoxLayout.Direction.TopToBottom if self.mode == "side" and self.width() < 520
                     else QBoxLayout.Direction.LeftToRight)
        if self.views_layout.direction() != direction:
            self.views_layout.setDirection(direction)

    def set_data(self, source, reference, warped, source_name, reference_name, common=None):
        self.source, self.reference, self.warped = source, reference, warped
        self.source_name, self.reference_name, self.common = source_name, reference_name, common
        self.render()

    def set_mode(self, mode):
        self.mode = mode
        self.arrange_views()
        self.render()

    def flash(self):
        self.flash_state = not self.flash_state
        self.render()

    def render(self):
        if self.source is None:
            return
        self.left.clear_annotations()
        self.right.clear_annotations()
        side = self.mode == "side"
        self.right_container.setVisible(side)
        if self.mode == "flash":
            if not self.timer.isActive():
                self.timer.start()
        else:
            self.timer.stop()
        if self.mode == "source":
            self.left_label.setText(f"原图 · {self.source_name}（裁剪和忽略区在原图坐标中绘制）")
            self.left.set_image(self.source)
            return
        if self.mode == "reference":
            self.left_label.setText(f"参考图有效范围 · {self.reference_name}")
            self.left.set_image(self.reference)
            return
        if self.warped is None:
            self.left_label.setText(f"{self.source_name} · 尚无有效配准结果，以原图显示")
            self.left.set_image(self.source)
            if side:
                self.right_label.setText(f"参考图 · {self.reference_name}")
                self.right.set_image(self.reference)
            return
        a, b = self.reference.copy(), self.warped.copy()
        if self.show_common and self.common is not None and self.common.shape == a.shape[:2]:
            a[self.common == 0] = 0
            b[self.common == 0] = 0
        if side:
            self.left_label.setText(f"参考图 · {self.reference_name}")
            self.right_label.setText(f"变换后 · {self.source_name}")
            self.left.set_image(a)
            self.right.set_image(b)
            return
        if self.mode == "checker":
            yy, xx = np.indices(a.shape[:2])
            choose = ((xx // 64 + yy // 64) % 2).astype(bool)
            rendered = a.copy()
            rendered[choose] = b[choose]
        elif self.mode == "edge":
            def gradient(image):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (3, 3), .7)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
                mag = cv2.magnitude(gx, gy)
                return np.clip(mag * 255 / max(1, np.percentile(mag, 99)), 0, 255).astype(np.uint8)
            ga, gb = gradient(a), gradient(b)
            rendered = np.stack([gb, ga, gb], axis=2)
        elif self.mode == "flash":
            rendered = b if self.flash_state else a
        else:
            rendered = cv2.addWeighted(a, 1-self.alpha, b, self.alpha, 0)
        if self.show_common and self.common is not None and self.common.shape == a.shape[:2]:
            contours, _ = cv2.findContours(self.common, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rendered, contours, -1, (80, 230, 100), 1)
        hint = "绿色=参考边界，紫色=当前边界" if self.mode == "edge" else "滚轮缩放 · 空格/中键平移 · 双击适应"
        self.left_label.setText(f"{self.source_name} → {self.reference_name}  |  {hint}")
        self.left.set_image(rendered)
