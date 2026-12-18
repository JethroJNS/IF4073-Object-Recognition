import sys
from time import perf_counter

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from object_recognition.classic.rps.classifier import RpsClassifier
from object_recognition.common.draw import draw_boxes
from object_recognition.common.imageio import read_image
from object_recognition.common.paths import RPS_MODEL, yolo_weights
from object_recognition.common.types import Result
from object_recognition.yolo.detector import YoloDetector

VIEW = (420, 320)
STAGE = (240, 180)
CAM = (640, 480)
SMOOTHING = 0.9


def to_pixmap(image: np.ndarray, size: tuple[int, int]) -> QPixmap:
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
    height, width, _ = rgb.shape
    qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimage).scaled(*size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def describe(result: Result) -> str:
    if result.label is None:
        return f"Tidak ada objek dikenali | Waktu: {result.time_ms:.1f} ms"
    confidence = "" if result.confidence is None else f" | Confidence: {result.confidence:.2f}"
    return f"Label: {result.label}{confidence} | Waktu: {result.time_ms:.1f} ms"


class Predictors:
    def __init__(self):
        self.cache = {}

    def get(self, problem: str, method: str):
        if (problem, method) not in self.cache:
            self.cache[(problem, method)] = self._build(problem, method)
        return self.cache[(problem, method)]

    def _build(self, problem: str, method: str):
        if method == "classic":
            if problem != "rps":
                raise RuntimeError("Metode klasik kartu remi belum tersedia")
            if not RPS_MODEL.exists():
                raise RuntimeError(f"Model klasik belum ada: {RPS_MODEL}. Jalankan classic.rps.train")
            return RpsClassifier.load()
        weights = yolo_weights(problem)
        if not weights.exists():
            raise RuntimeError(f"Bobot YOLO belum ada: {weights}. Jalankan yolo.train")
        return YoloDetector(weights)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pengenalan Objek: Klasik vs YOLO")
        self.predictors = Predictors()
        self.image = None
        self.camera = None
        self.predictor = None
        self.fps = 0.0
        self.last_tick = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._grab_frame)

        self.problem = QComboBox()
        self.problem.addItem("Gunting-Batu-Kertas", "rps")
        self.problem.addItem("Kartu Remi", "cards")
        self.problem.currentIndexChanged.connect(self.stop_camera)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._image_tab(), "Gambar")
        self.tabs.addTab(self._webcam_tab(), "Webcam (YOLO)")
        self.tabs.currentChanged.connect(self.stop_camera)

        top = QHBoxLayout()
        top.addWidget(QLabel("Masalah"))
        top.addWidget(self.problem)
        top.addStretch()
        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.tabs)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

    def _image_tab(self) -> QWidget:
        self.method = QComboBox()
        self.method.addItem("Klasik", "classic")
        self.method.addItem("YOLO", "yolo")
        open_button = QPushButton("Buka citra")
        open_button.clicked.connect(self.open_image)
        run_button = QPushButton("Kenali")
        run_button.clicked.connect(self.recognize)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Metode"))
        controls.addWidget(self.method)
        controls.addWidget(open_button)
        controls.addWidget(run_button)
        controls.addStretch()

        self.input_view = QLabel()
        self.input_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.input_view.setFixedSize(*VIEW)
        self.stages = []
        stage_row = QHBoxLayout()
        for _ in range(3):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            caption = QLabel()
            view = QLabel()
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setFixedSize(*STAGE)
            cell_layout.addWidget(caption)
            cell_layout.addWidget(view)
            cell.hide()
            stage_row.addWidget(cell)
            self.stages.append((cell, caption, view))
        self.result_text = QLabel("Buka citra lalu tekan Kenali.")

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.input_view)
        layout.addLayout(stage_row)
        layout.addWidget(self.result_text)
        page = QWidget()
        page.setLayout(layout)
        return page

    def _webcam_tab(self) -> QWidget:
        self.cam_button = QPushButton("Mulai webcam")
        self.cam_button.clicked.connect(self.toggle_camera)
        self.cam_view = QLabel()
        self.cam_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_view.setFixedSize(*CAM)
        self.cam_text = QLabel("Webcam belum berjalan.")

        layout = QVBoxLayout()
        layout.addWidget(self.cam_button)
        layout.addWidget(self.cam_view)
        layout.addWidget(self.cam_text)
        page = QWidget()
        page.setLayout(layout)
        return page

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pilih citra", "", "Citra (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        self.image = read_image(path)
        self.input_view.setPixmap(to_pixmap(self.image, VIEW))
        self._show_stages({})
        self.result_text.setText("Tekan Kenali untuk memproses citra.")

    def recognize(self) -> None:
        if self.image is None:
            self.result_text.setText("Buka citra terlebih dahulu.")
            return
        try:
            predictor = self.predictors.get(self.problem.currentData(), self.method.currentData())
        except RuntimeError as error:
            self.result_text.setText(str(error))
            return
        result = predictor.predict(self.image)
        self.input_view.setPixmap(to_pixmap(draw_boxes(self.image, result.boxes), VIEW))
        self._show_stages(result.intermediates)
        self.result_text.setText(describe(result))

    def _show_stages(self, stages: dict[str, np.ndarray]) -> None:
        items = list(stages.items())
        for index, (cell, caption, view) in enumerate(self.stages):
            if index < len(items):
                name, image = items[index]
                caption.setText(name)
                view.setPixmap(to_pixmap(image, STAGE))
                cell.show()
            else:
                cell.hide()

    def toggle_camera(self) -> None:
        if self.timer.isActive():
            self.stop_camera()
            return
        try:
            self.predictor = self.predictors.get(self.problem.currentData(), "yolo")
        except RuntimeError as error:
            self.cam_text.setText(str(error))
            return
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera = None
            self.cam_text.setText("Webcam tidak bisa dibuka.")
            return
        self.fps = 0.0
        self.last_tick = perf_counter()
        self.timer.start(0)
        self.cam_button.setText("Berhenti")

    def stop_camera(self) -> None:
        self.timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.cam_button.setText("Mulai webcam")

    def _grab_frame(self) -> None:
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            self.cam_text.setText("Frame webcam tidak bisa dibaca.")
            return
        result = self.predictor.predict(frame)
        now = perf_counter()
        instant = 1 / max(now - self.last_tick, 1e-6)
        self.last_tick = now
        self.fps = instant if self.fps == 0.0 else SMOOTHING * self.fps + (1 - SMOOTHING) * instant
        self.cam_view.setPixmap(to_pixmap(draw_boxes(frame, result.boxes), CAM))
        self.cam_text.setText(f"Objek: {len(result.boxes)} | Inferensi: {result.time_ms:.1f} ms | FPS: {self.fps:.1f}")

    def closeEvent(self, event) -> None:
        self.stop_camera()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(980, 760)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
