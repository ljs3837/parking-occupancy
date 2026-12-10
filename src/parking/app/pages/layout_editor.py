"""확정된 관제 레이아웃의 칸 모양·이름을 크게 본 CCTV 화면 안에서 바로 고친다."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from parking.app.annotator.canvas import Canvas

EDIT_HINT = (
    "휠: 확대·축소 · 빈 곳 끌기: 화면 이동 · 칸 클릭 후 꼭짓점·칸 끌기: 모양 수정 · "
    "그리기: 네 점 클릭 · Del: 칸 삭제 · Ctrl+Z: 되돌리기"
)


def _tool_button(text: str, tip: str, *, checkable: bool = False) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("smallBtn")
    button.setToolTip(tip)
    button.setCheckable(checkable)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return button


class LayoutEditPanel(QWidget):
    """칸 편집 캔버스 + 칸 이름 목록. 저장하면 saved(spaces), 취소하면 cancelled."""

    saved = pyqtSignal(list)
    cancelled = pyqtSignal()

    def __init__(self, image: QImage, spaces: list[dict], parent=None, *, prefix: str = ""):
        super().__init__(parent)
        self._names: dict[str, str] = {}
        # 새로 그린 칸 이름. 확정 때와 같은 ‘카메라번호-순번’으로 이어 붙인다.
        self._prefix = prefix.strip() or "cam"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ── 도구: 모드 · 확대 · 저장
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.select_btn = _tool_button("선택 (V)", "칸을 눌러 고르고 꼭짓점이나 칸을 끌어 옮깁니다", checkable=True)
        self.draw_btn = _tool_button("새 칸 그리기 (D)", "네 점을 차례로 클릭하면 칸이 만들어집니다", checkable=True)
        modes = QButtonGroup(self)
        modes.setExclusive(True)
        modes.addButton(self.select_btn)
        modes.addButton(self.draw_btn)
        self.select_btn.setChecked(True)
        self.select_btn.clicked.connect(lambda: self._set_mode("select"))
        self.draw_btn.clicked.connect(lambda: self._set_mode("draw"))
        delete_btn = _tool_button("칸 삭제", "선택한 칸을 지웁니다 (Del)")
        delete_btn.clicked.connect(self._delete)
        undo_btn = _tool_button("되돌리기", "마지막 수정을 취소합니다 (Ctrl+Z)")
        undo_btn.clicked.connect(self._undo)
        zoom_out = _tool_button("－", "축소 (휠 아래)")
        zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.25))
        zoom_in = _tool_button("＋", "확대 (휠 위)")
        zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        fit_btn = _tool_button("화면 맞춤", "전체가 보이게 되돌립니다 (F)")
        fit_btn.clicked.connect(self._fit)
        cancel = QPushButton("취소")
        cancel.setToolTip("고친 내용을 버리고 영상으로 돌아갑니다 (Esc)")
        cancel.clicked.connect(self._cancel)
        save = QPushButton("저장")
        save.setObjectName("primaryBtn")
        save.setToolTip("칸 모양과 이름을 저장하고 영상으로 돌아갑니다")
        save.clicked.connect(self._save)
        for widget in (self.select_btn, self.draw_btn, delete_btn, undo_btn):
            bar.addWidget(widget)
        bar.addSpacing(10)
        for widget in (zoom_out, zoom_in, fit_btn):
            bar.addWidget(widget)
        bar.addStretch(1)
        bar.addWidget(cancel)
        bar.addWidget(save)
        root.addLayout(bar)

        hint = QLabel(EDIT_HINT)
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8b9bb0;font-size:11px;")
        root.addWidget(hint)

        # ── 캔버스 | 칸 이름
        body = QHBoxLayout()
        body.setSpacing(8)
        self.canvas = Canvas()
        self.canvas.setMinimumSize(240, 160)
        self.canvas.pan_on_empty = True
        self.canvas.names = self._names
        self.canvas.shape_color = QColor("#1e90ff")
        polygons = []
        for index, space in enumerate(spaces, start=1):
            poly_id = f"p{index}"
            self._names[poly_id] = str(space.get("space_id") or self._next_name())
            polygons.append(
                {"id": poly_id, "points": space.get("points") or [], "tags": [], "label": "parking_space"}
            )
        self.canvas.load_qimage(image, polygons)
        self.canvas.mode = "select"
        body.addWidget(self.canvas, 1)

        side_frame = QFrame()
        side_frame.setObjectName("sideCard")
        side_frame.setFixedWidth(190)
        side = QVBoxLayout(side_frame)
        side.setContentsMargins(8, 8, 8, 8)
        side.setSpacing(6)
        title = QLabel("칸 이름")
        title.setStyleSheet("color:#e7eef7;font-weight:700;")
        side.addWidget(title)
        self.space_list = QListWidget()
        self.space_list.currentItemChanged.connect(self._select_from_list)
        side.addWidget(self.space_list, 1)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("이름 입력 후 Enter")
        self.name_edit.returnPressed.connect(self._apply_name)
        self.name_edit.editingFinished.connect(self._apply_name)
        side.addWidget(self.name_edit)
        body.addWidget(side_frame)
        root.addLayout(body, 1)

        self.canvas.selection_changed.connect(self._sync_list)
        self.canvas.changed.connect(self._sync_list)
        context = Qt.ShortcutContext.WidgetWithChildrenShortcut
        for key, slot in (
            (Qt.Key.Key_Delete, self._delete),
            (Qt.Key.Key_Backspace, self._delete),
            ("D", lambda: self._set_mode("draw")),
            ("V", lambda: self._set_mode("select")),
            ("F", self._fit),
            ("Ctrl+Z", self._undo),
            (Qt.Key.Key_Escape, self._cancel),
        ):
            QShortcut(QKeySequence(key), self, activated=slot, context=context)
        self._sync_list()
        self._original = self.result_spaces()
        # 위젯이 자리를 잡은 뒤 화면에 맞춘다.
        QTimer.singleShot(0, self._fit)

    def _next_name(self) -> str:
        """지금 쓰는 ‘접두어-번호’ 중 가장 큰 번호 다음."""
        head = f"{self._prefix}-"
        numbers = [
            int(name[len(head):])
            for name in self._names.values()
            if name.startswith(head) and name[len(head):].isdigit()
        ]
        return f"{head}{max(numbers, default=0) + 1}"

    def _fit(self):
        self.canvas.fit()

    def _set_mode(self, mode: str):
        self.canvas.mode = mode
        self.canvas.draft.clear()
        (self.draw_btn if mode == "draw" else self.select_btn).setChecked(True)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if mode == "draw" else Qt.CursorShape.ArrowCursor)
        self.canvas.update()

    def _delete(self):
        self.canvas.delete_selected()
        self._sync_list()

    def _undo(self):
        if self.canvas.undo():
            self._sync_list()

    def _sync_list(self):
        current = self.canvas.selected_id
        self.space_list.blockSignals(True)
        self.space_list.clear()
        chosen = None
        for polygon in self.canvas.polygons:
            poly_id = polygon["id"]
            name = self._names.get(poly_id) or self._next_name()
            self._names[poly_id] = name
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, poly_id)
            self.space_list.addItem(item)
            if poly_id == current:
                chosen = item
        if chosen is not None:
            self.space_list.setCurrentItem(chosen)
            self.name_edit.setText(chosen.text())
        else:
            self.space_list.clearSelection()
            self.name_edit.clear()
        self.space_list.blockSignals(False)
        self.canvas.update()

    def _select_from_list(self, current, _previous):
        if current is None:
            return
        poly_id = current.data(Qt.ItemDataRole.UserRole)
        self.canvas.selected_id = poly_id
        self.canvas.selected_ids = {poly_id}
        self.name_edit.setText(current.text())
        self.canvas.update()

    def _apply_name(self):
        item = self.space_list.currentItem()
        if item is None:
            return
        name = self.name_edit.text().strip()
        if not name:
            return
        poly_id = item.data(Qt.ItemDataRole.UserRole)
        self._names[poly_id] = name
        item.setText(name)
        self.canvas.update()

    def _cancel(self):
        if self.result_spaces() != self._original:
            answer = QMessageBox.question(
                self,
                "편집 취소",
                "고친 내용을 버리고 영상으로 돌아갈까요?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        self.cancelled.emit()

    def _save(self):
        self.saved.emit(self.result_spaces())

    def result_spaces(self) -> list[dict]:
        self._apply_name()
        spaces = []
        used: dict[str, int] = {}
        for polygon in self.canvas.export_polygons():
            raw = self._names.get(polygon["id"]) or self._next_name()
            name = raw.strip() or self._next_name()
            used[name] = used.get(name, 0) + 1
            if used[name] > 1:
                name = f"{name}_{used[name]}"
            points = polygon.get("points") or []
            if len(points) < 3:
                continue
            spaces.append({"space_id": name, "points": points, "label": "parking_space"})
        return spaces
