from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from parking.training.prepare import list_data_folders
from parking.training.yolo_ft import PRETRAINED_POSE, TEST_ROUND_2_AUGMENTATION, TEST_ROUND_2_HELP, training_starters


class TrainWorker(QThread):
    log = pyqtSignal(str)
    done = pyqtSignal(str)
    fail = pyqtSignal(str)

    def __init__(
        self,
        kind: str,
        epochs: int,
        batch: int,
        model_name: str,
        folders: list[str],
        *,
        augmentation: dict[str, float] | None = None,
        min_slot_px: float = 0.0,
    ):
        super().__init__()
        self.kind = kind
        self.epochs = epochs
        self.batch = batch
        self.model_name = model_name
        self.folders = folders
        self.augmentation = augmentation
        self.min_slot_px = min_slot_px
        self._stop = False

    def request_stop(self):
        self._stop = True

    def _should_stop(self) -> bool:
        return self._stop

    def run(self):
        try:
            def log(msg: str):
                self.log.emit(str(msg))

            from parking.training.yolo_ft import train_yolo

            path = train_yolo(
                epochs=self.epochs,
                batch=self.batch,
                model_name=self.model_name,
                folders=set(self.folders),
                augmentation_overrides=self.augmentation,
                min_slot_px=self.min_slot_px,
                log=log,
                should_stop=self._should_stop,
            )
            self.done.emit(str(path))
        except Exception as e:
            self.fail.emit(str(e))


class ModelCard(QFrame):
    start_clicked = pyqtSignal()

    def __init__(self, title: str, detail: str, parent=None):
        super().__init__(parent)
        self.setObjectName("heroCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(8)

        h = QLabel(title)
        h.setStyleSheet("color:#e7eef7;font-size:18px;font-weight:700;")
        layout.addWidget(h)

        self.subtitle = QLabel()
        self.subtitle.setStyleSheet("color:#2ec4b6;font-size:12px;font-weight:600;")
        layout.addWidget(self.subtitle)

        d = QLabel(detail)
        d.setWordWrap(True)
        d.setStyleSheet("color:#8b9bb0;")
        layout.addWidget(d)

        form = QFormLayout()
        form.setSpacing(6)
        self.model = QComboBox()
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 200)
        self.epochs.setValue(5)
        self.epoch_label = QLabel("추가 에폭")
        self.batch = QSpinBox()
        self.batch.setRange(1, 128)
        self.batch.setValue(4)
        form.addRow("시작 모델", self.model)
        form.addRow(self.epoch_label, self.epochs)
        form.addRow("batch", self.batch)
        self.min_slot = QSpinBox()
        self.min_slot.setRange(0, 40)
        self.min_slot.setValue(0)
        self.min_slot.setSuffix(" px")
        self.min_slot.setSpecialValueText("끔")
        self.min_slot.setToolTip(
            "기본 끔. 학습 해상도(긴 변 640)로 줄였을 때 칸의 짧은 변이 이 값보다 작으면 "
            "그 칸을 사진에서 회색으로 칠하고 라벨에서 뺍니다. 라벨만 지우면 '주차칸 아님'으로 "
            "학습되기 때문에 픽셀째 지웁니다. 검증 사진에도 같이 적용되므로, 값을 바꾼 모델끼리는 "
            "검증 점수를 그대로 비교할 수 없습니다. 참고: GoPro 라벨은 8px 미만이 약 22%입니다."
        )
        min_slot_label = QLabel("작은 칸 제외")
        min_slot_label.setToolTip(self.min_slot.toolTip())
        form.addRow(min_slot_label, self.min_slot)
        layout.addLayout(form)

        aug_title = QLabel("증강 (마우스 올리면 설명)")
        aug_title.setStyleSheet("color:#8b9bb0;")
        layout.addWidget(aug_title)
        aug_grid = QGridLayout()
        aug_grid.setHorizontalSpacing(10)
        aug_grid.setVerticalSpacing(4)
        self.aug_spins: dict[str, QDoubleSpinBox] = {}
        spin_ranges = {
            "degrees": (0.0, 45.0, 1),
            "perspective": (0.0, 0.001, 4),
            "scale": (0.0, 1.0, 2),
            "translate": (0.0, 0.5, 2),
            "mosaic": (0.0, 1.0, 2),
        }
        for index, (name, default) in enumerate(TEST_ROUND_2_AUGMENTATION.items()):
            low, high, decimals = spin_ranges[name]
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(decimals)
            spin.setSingleStep(10 ** (-decimals) if decimals else 1.0)
            spin.setValue(float(default))
            spin.setToolTip(TEST_ROUND_2_HELP[name])
            label = QLabel(name)
            label.setToolTip(TEST_ROUND_2_HELP[name])
            row, col = divmod(index, 3)
            cell = QHBoxLayout()
            cell.addWidget(label)
            cell.addWidget(spin)
            aug_grid.addLayout(cell, row, col)
            self.aug_spins[name] = spin
        layout.addLayout(aug_grid)

        folder_label = QLabel("data 폴더")
        folder_label.setStyleSheet("color:#8b9bb0;")
        layout.addWidget(folder_label)
        self.folders = QListWidget()
        self.folders.setMaximumHeight(110)
        layout.addWidget(self.folders)
        self.reload_folders()

        self.btn = QPushButton("추가 학습 시작")
        self.model.currentIndexChanged.connect(self._sync_model)
        self.reload_models()
        self.btn.clicked.connect(self.start_clicked.emit)
        layout.addWidget(self.btn)

    def reload_models(self) -> None:
        selected = self.model.currentIndex()
        self.model.clear()
        segment, pose = training_starters()
        pose_label = "YOLO11s-Pose (기본 사전학습)" if pose == PRETRAINED_POSE else "YOLO11s-Pose"
        choice = -1
        for index, (label, path) in enumerate((("YOLO11n-Seg", segment), (pose_label, pose))):
            available = path == PRETRAINED_POSE or Path(path).is_file()
            self.model.addItem(label if available else f"{label} (파일 없음)", path)
            self.model.setItemData(index, path, Qt.ItemDataRole.ToolTipRole)
            self.model.model().item(index).setEnabled(available)
            if available and (choice < 0 or selected == index):
                choice = index
        self.model.setCurrentIndex(choice)
        self._sync_model()

    def _sync_model(self):
        self.subtitle.setText(self.model.currentText() or "시작 모델 파일이 없습니다.")
        self.btn.setEnabled(self.model.isEnabled() and self.model.currentIndex() >= 0)

    def reload_folders(self) -> None:
        previous = {
            self.folders.item(index).text(): self.folders.item(index).checkState()
            for index in range(self.folders.count())
        }
        self.folders.clear()
        for name in list_data_folders():
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(previous.get(name, Qt.CheckState.Checked))
            self.folders.addItem(item)

    def selected_folders(self) -> list[str]:
        names = []
        for index in range(self.folders.count()):
            item = self.folders.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                names.append(item.text())
        return names

    def params(self) -> tuple[int, int, str]:
        return self.epochs.value(), self.batch.value(), str(self.model.currentData())

    def min_slot_px(self) -> float:
        return float(self.min_slot.value())

    def augmentation_values(self) -> dict[str, float]:
        return {name: float(spin.value()) for name, spin in self.aug_spins.items()}

    def set_busy(self, busy: bool):
        self.model.setEnabled(not busy)
        self._sync_model()
        self.epochs.setEnabled(not busy)
        self.batch.setEnabled(not busy)
        self.min_slot.setEnabled(not busy)
        for spin in self.aug_spins.values():
            spin.setEnabled(not busy)
        # 목록 자체를 끄면 스크롤도 막힌다. 학습 중에는 체크만 못 바꾸게 하고 스크롤은 살린다.
        for index in range(self.folders.count()):
            item = self.folders.item(index)
            if busy:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            else:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)


class TrainPage(QWidget):
    status_message = pyqtSignal(str)
    model_saved = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: TrainWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        title = QLabel("학습")
        title.setStyleSheet("color:#e7eef7;font-size:22px;font-weight:700;")
        root.addWidget(title)

        desc = QLabel("주차칸 YOLO 학습. data 폴더는 여러 개 선택 가능(기본 전체).")
        desc.setWordWrap(True)
        desc.setStyleSheet("color:#8b9bb0;")
        root.addWidget(desc)

        self.yolo_card = ModelCard(
            "YOLO 파인튜닝",
            "주차칸 좌표만 학습합니다. 점유는 나중에 차량 YOLO로 판정합니다.",
        )
        self.yolo_card.start_clicked.connect(self._start)
        root.addWidget(self.yolo_card)

        row = QHBoxLayout()
        self.stop_btn = QPushButton("중지")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        row.addWidget(self.stop_btn)
        row.addStretch(1)
        root.addLayout(row)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("학습 로그가 여기에 표시됩니다…")
        self.log.setMinimumHeight(220)
        root.addWidget(self.log, 1)

    def showEvent(self, event):
        if self.worker is None or not self.worker.isRunning():
            self.yolo_card.reload_models()
        super().showEvent(event)

    def _append(self, msg: str):
        self.log.append(msg)
        self.status_message.emit(msg[:80])

    def _set_busy(self, busy: bool):
        self.yolo_card.set_busy(busy)
        self.stop_btn.setEnabled(busy)

    def _start(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "학습", "이미 학습이 진행 중입니다.")
            return
        epochs, batch, model_name = self.yolo_card.params()
        if model_name != PRETRAINED_POSE and not Path(model_name).is_file():
            self.yolo_card.reload_models()
            QMessageBox.warning(self, "학습", "선택한 시작 모델 파일을 찾을 수 없습니다.")
            return
        folders = self.yolo_card.selected_folders()
        if not folders:
            QMessageBox.information(self, "학습", "사용할 data 폴더를 하나 이상 선택하세요.")
            return
        augmentation = self.yolo_card.augmentation_values()
        min_slot_px = self.yolo_card.min_slot_px()
        self.log.clear()
        self._append(
            f"=== YOLO 학습 시작 ({model_name}, epochs={epochs}, batch={batch}, folders={', '.join(folders)}) ==="
        )
        self._append(
            "[UI] 증강: " + ", ".join(f"{name}={value:g}" for name, value in augmentation.items())
        )
        self._append(
            f"[UI] 작은 칸 제외: 짧은 변 {min_slot_px:g}px 미만 회색 처리 (학습·검증)"
            if min_slot_px > 0
            else "[UI] 작은 칸 제외: 끔"
        )
        self.worker = TrainWorker(
            "yolo",
            epochs,
            batch,
            model_name,
            folders,
            augmentation=augmentation,
            min_slot_px=min_slot_px,
        )
        self.worker.log.connect(self._append)
        self.worker.done.connect(self._on_done)
        self.worker.fail.connect(self._on_fail)
        self._set_busy(True)
        self.worker.start()

    def _stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self._append("[UI] 중지 요청… 현재 배치가 끝나면 검증 후 best.pt를 저장하고 멈춥니다")

    def _on_done(self, path: str):
        self.yolo_card.reload_models()
        self._set_busy(False)
        self.model_saved.emit(path)
        self._append(f"=== 완료: {path} ===")
        QMessageBox.information(self, "학습 완료", f"가중치 저장:\n{path}")

    def _on_fail(self, err: str):
        self._set_busy(False)
        self._append(f"=== 실패: {err} ===")
        QMessageBox.warning(self, "학습 실패", err)
