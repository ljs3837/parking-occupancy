from __future__ import annotations

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from parking.app.annotator import AnnotatorPage
from parking.app.pages.home import HomePage
from parking.app.pages.monitor import DETECTOR, MonitorPage
from parking.app.pages.train import TrainPage
from parking.app.style import APP_STYLE
from parking.perception.live import list_models


class AppShell(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Parking Occupancy")
        self.resize(1480, 900)
        self.setStyleSheet(APP_STYLE)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        nav = QFrame()
        nav.setObjectName("navRail")
        nav.setFixedWidth(230)
        nav_layout = QVBoxLayout(nav)
        nav_layout.setContentsMargins(14, 18, 14, 18)
        nav_layout.setSpacing(8)

        brand = QLabel("Parking One")
        brand.setObjectName("brandTitle")
        brand_sub = QLabel("통합 실행")
        brand_sub.setObjectName("brandSub")
        nav_layout.addWidget(brand)
        nav_layout.addWidget(brand_sub)
        nav_layout.addSpacing(12)

        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {}
        self.nav_buttons: dict[str, QPushButton] = {}

        self.home = HomePage()
        self.annotator = AnnotatorPage()
        self.annotator.status_message.connect(self._set_status)

        self.monitor = MonitorPage()
        self.monitor.status_message.connect(self._set_status)
        self.train = TrainPage()
        self.train.status_message.connect(self._set_status)
        self.train.model_saved.connect(lambda path: self.refresh_models(trained_path=path))

        for key, title, page in [
            ("home", "홈", self.home),
            ("annotate", "색인", self.annotator),
            ("monitor", "관제", self.monitor),
            ("train", "학습", self.train),
        ]:
            self.pages[key] = page
            self.stack.addWidget(page)
            btn = QPushButton(title)
            btn.setObjectName("navBtn")
            btn.setProperty("active", "false")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self.goto(k))
            self.nav_buttons[key] = btn
            nav_layout.addWidget(btn)

        nav_layout.addStretch(1)
        model_title = QLabel("모델")
        model_title.setObjectName("brandSub")
        nav_layout.addWidget(model_title)
        refresh_models = QPushButton("새로고침")
        refresh_models.clicked.connect(self.refresh_models)
        nav_layout.addWidget(refresh_models)
        self.model_list = QListWidget()
        self.model_list.setMinimumHeight(140)
        self.model_list.currentItemChanged.connect(lambda item, _: self.select_model(item, from_user=True))
        self.model_list.itemClicked.connect(
            lambda item: self.monitor.preview_current_model(item.data(Qt.ItemDataRole.UserRole))
        )
        nav_layout.addWidget(self.model_list)

        infer_form = QFormLayout()
        infer_form.setContentsMargins(0, 0, 0, 0)
        infer_form.setSpacing(6)
        self.conf_box = QDoubleSpinBox()
        self.conf_box.setRange(0.05, 0.95)
        self.conf_box.setSingleStep(0.025)
        self.conf_box.setDecimals(3)
        self.conf_box.setValue(0.375)
        self.conf_box.setToolTip(
            "주차칸 모델에서 이 점수보다 낮은 검출은 버립니다. 차량 탐지 임계값(0.35)과는 별개이며 "
            "모델을 다시 학습하지 않습니다."
        )
        self.conf_box.valueChanged.connect(self._apply_inference_options)
        infer_form.addRow("주차칸 임계값", self.conf_box)
        nav_layout.addLayout(infer_form)

        layout.addWidget(nav)
        layout.addWidget(self.stack, 1)

        self.status = self.statusBar()
        self.status.showMessage("준비")
        self.refresh_models()
        self._apply_inference_options()
        self.goto("home")

    def refresh_models(self, *, trained_path: str | None = None):
        current = self.model_list.currentItem()
        selected = trained_path or (current.data(Qt.ItemDataRole.UserRole)["path"] if current else None)
        models = list_models()
        if not models:
            self.model_list.clear()
            return
        preferred = next((i for i, m in enumerate(models) if m.get("preferred")), None)
        if preferred is None:
            preferred = next((i for i, m in enumerate(models) if m["kind"] == "occupancy"), 0)
        chosen = next((i for i, m in enumerate(models) if m["path"] == selected), preferred)
        with QSignalBlocker(self.model_list):
            self.model_list.clear()
            for model in models:
                item = QListWidgetItem(model["label"])
                item.setData(Qt.ItemDataRole.UserRole, model)
                item.setToolTip(model["path"])
                self.model_list.addItem(item)
            self.model_list.setCurrentRow(chosen)
        self.select_model(self.model_list.item(chosen), from_user=trained_path is not None)

    def select_model(self, item: QListWidgetItem | None, *, from_user: bool = False):
        if item is None:
            return
        model = item.data(Qt.ItemDataRole.UserRole)
        changed = (model["kind"], model["path"]) != (DETECTOR.kind, DETECTOR.path)
        if changed:
            DETECTOR.use(model["kind"], model["path"], model["label"])
        occupancy = model["kind"] == "occupancy"
        if from_user or changed:
            self.monitor.on_model_selected(model, preview=from_user)
        if occupancy:
            self.status.showMessage(f"주차칸 모델 선택 · {model['label']}")
        elif model["kind"] == "cnn":
            self.status.showMessage("CNN은 지원 예정. 지금은 차량 YOLO만 사용합니다.")
        else:
            self.status.showMessage("관제: 차량 YOLO + 고정 레이아웃 점유")

    def _apply_inference_options(self, *_args):
        DETECTOR.set_inference(conf=float(self.conf_box.value()))
        self.monitor.update_live_inference()

    def _set_status(self, msg: str):
        self.status.showMessage(msg)

    def goto(self, key: str):
        if key != "annotate" and self.stack.currentWidget() is self.annotator:
            if not self.annotator.confirm_leave():
                return
        if key != "monitor" and self.stack.currentWidget() is self.monitor:
            self.monitor.pause_all()

        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        for k, btn in self.nav_buttons.items():
            btn.setProperty("active", "true" if k == key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        titles = {
            "home": "홈",
            "annotate": "색인",
            "monitor": "관제",
            "train": "학습",
        }
        self.status.showMessage(titles.get(key, key))

    def closeEvent(self, event):
        if self.stack.currentWidget() is self.annotator and not self.annotator.confirm_leave():
            event.ignore()
            return
        self.monitor.stop_all()
        event.accept()
