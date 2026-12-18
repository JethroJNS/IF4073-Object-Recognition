from __future__ import annotations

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

from object_recognition.application import RecognitionService
from object_recognition.common.draw import draw_boxes
from object_recognition.common.imageio import read_image
from object_recognition.domain import Method, ModelUnavailableError, Problem, Recognizer, Result

VIEW = (440, 320)
STAGE = (210, 160)
CAM = (640, 480)
MAX_STAGES = 4
SMOOTHING = 0.9


def to_pixmap(image: np.ndarray, size: tuple[int, int]) -> QPixmap:
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
    height, width, _ = rgb.shape
    qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimage).scaled(
        *size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def format_headline(result: Result) -> str:
    if result.label is None:
        return "Tidak ada objek terdeteksi"
    if result.confidence is None:
        return f"Terdeteksi: {result.label}"
    return f"Terdeteksi: {result.label} ({result.confidence:.2f})"


def format_webcam_detections(result: Result) -> str:
    if not result.boxes:
        return "Tidak ada objek terdeteksi"
    items = [
        f"{box.label} ({box.confidence:.2f})" if box.confidence is not None else box.label
        for box in result.boxes[:4]
    ]
    return "Terdeteksi: " + "  |  ".join(items)


def format_details(result: Result) -> str:
    lines = [f"Waktu proses: {result.time_ms:.1f} ms", *result.details]
    return "\n".join(lines)


class MainWindow(QMainWindow):
    def __init__(self, service: RecognitionService | None = None):
        super().__init__()
        self.setWindowTitle("IF4073 Tugas 4 — Pengenalan Objek: Klasik vs YOLO")
        self.service = service or RecognitionService()
        self.image: np.ndarray | None = None
        self.camera: cv2.VideoCapture | None = None
        self.realtime_recognizer: Recognizer | None = None
        self.fps = 0.0
        self.last_tick = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._grab_frame)

        self.problem = QComboBox()
        for problem in Problem:
            self.problem.addItem(problem.display_name, problem)
        self.problem.currentIndexChanged.connect(self.stop_camera)

        reload_button = QPushButton("Muat ulang model")
        reload_button.clicked.connect(self.reload_models)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._image_tab(), "Gambar")
        self.tabs.addTab(self._webcam_tab(), "Webcam (YOLO)")
        self.tabs.currentChanged.connect(self.stop_camera)

        top = QHBoxLayout()
        top.addWidget(QLabel("Masalah"))
        top.addWidget(self.problem)
        top.addStretch()
        top.addWidget(reload_button)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.tabs)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

    def _image_tab(self) -> QWidget:
        self.method = QComboBox()
        for method in Method:
            self.method.addItem(method.display_name, method)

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

        self.stages: list[tuple[QWidget, QLabel, QLabel]] = []
        stage_row = QHBoxLayout()
        for _ in range(MAX_STAGES):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            caption = QLabel()
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view = QLabel()
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setFixedSize(*STAGE)
            cell_layout.addWidget(caption)
            cell_layout.addWidget(view)
            cell.hide()
            stage_row.addWidget(cell)
            self.stages.append((cell, caption, view))

        self.result_headline = QLabel("Belum ada hasil")
        self.result_headline.setStyleSheet("font-size: 18px; font-weight: bold; padding: 4px 0;")
        self.result_headline.setWordWrap(True)

        self.result_text = QLabel("Buka citra lalu tekan Kenali.")
        self.result_text.setWordWrap(True)

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.input_view, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addLayout(stage_row)
        layout.addWidget(self.result_headline)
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

        self.cam_result_label = QLabel("Belum ada deteksi")
        self.cam_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_result_label.setWordWrap(True)
        self.cam_result_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; padding: 8px; "
            "border: 1px solid #888; border-radius: 6px;"
        )

        self.cam_text = QLabel("Webcam belum berjalan.")
        self.cam_text.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout()
        layout.addWidget(self.cam_button)
        layout.addWidget(self.cam_view, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.cam_result_label)
        layout.addWidget(self.cam_text)
        page = QWidget()
        page.setLayout(layout)
        return page

    def reload_models(self) -> None:
        self.stop_camera()
        self.service.reload_models()
        self.result_text.setText("Cache model dibersihkan; model akan dimuat ulang saat dikenali.")

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih citra", "", "Citra (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return
        try:
            self.image = read_image(path)
        except ValueError as error:
            self.result_text.setText(str(error))
            return
        self.input_view.setPixmap(to_pixmap(self.image, VIEW))
        self._show_stages({})
        self.result_headline.setText("Belum ada hasil")
        self.result_text.setText("Tekan Kenali untuk memproses citra.")

    def recognize(self) -> None:
        if self.image is None:
            self.result_text.setText("Buka citra terlebih dahulu.")
            return
        problem: Problem = self.problem.currentData()
        method: Method = self.method.currentData()
        try:
            result = self.service.recognize_image(problem, method, self.image)
        except ModelUnavailableError as error:
            self.result_headline.setText("Model belum tersedia")
            self.result_text.setText(str(error))
            return
        self.input_view.setPixmap(to_pixmap(draw_boxes(self.image, result.boxes), VIEW))
        self._show_stages(result.intermediates)
        self.result_headline.setText(format_headline(result))
        self.result_text.setText(format_details(result))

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
        problem: Problem = self.problem.currentData()
        try:
            self.realtime_recognizer = self.service.get_realtime_recognizer(problem)
        except ModelUnavailableError as error:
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
        self.realtime_recognizer = None
        self.cam_button.setText("Mulai webcam")
        self.cam_result_label.setText("Belum ada deteksi")

    def _grab_frame(self) -> None:
        if self.camera is None or self.realtime_recognizer is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            self.cam_text.setText("Frame webcam tidak bisa dibaca.")
            return
        result = self.realtime_recognizer.predict(frame)
        now = perf_counter()
        instant = 1 / max(now - self.last_tick, 1e-6)
        self.last_tick = now
        self.fps = instant if self.fps == 0.0 else SMOOTHING * self.fps + (1 - SMOOTHING) * instant
        self.cam_view.setPixmap(to_pixmap(draw_boxes(frame, result.boxes), CAM))
        self.cam_result_label.setText(format_webcam_detections(result))
        self.cam_text.setText(
            f"Objek: {len(result.boxes)} | Inferensi: {result.time_ms:.1f} ms | FPS: {self.fps:.1f}"
        )

    def closeEvent(self, event) -> None:
        self.stop_camera()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1020, 780)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
