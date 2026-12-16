from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PyQt6.QtCore import QDir, QEvent, QSortFilterProxyModel, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFileSystemModel, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QSplitter,
    QToolBar, QTreeView, QVBoxLayout, QWidget,
)

from parking.app.annotator.canvas import Canvas
from parking.app.annotator.io import (
    annot_path,
    annotation_needs_aihub_convert,
    apply_folder_annotations,
    has_source_annotation,
    load_annotation,
    occupancy_of,
    polygons_from_folder_layout,
    save_annotation,
    shares_folder_annotation,
    supports_folder_apply,
)
from parking.app.paths import ANNOT_DIR, DATA_DIR, IMAGE_EXTS


class _AnnotatedFsModel(QFileSystemModel):
    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.ForegroundRole and index.column() == 0 and not self.isDir(index):
            path = Path(self.filePath(index))
            if path.suffix.lower() in IMAGE_EXTS:
                try:
                    rel = path.resolve().relative_to(DATA_DIR.resolve())
                except (OSError, ValueError):
                    rel = None
                if rel is not None and has_source_annotation(rel.as_posix()):
                    return QColor("#2ec4b6")
        return super().data(index, role)


class _NameFilterProxy(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.query = ""
        self.setRecursiveFilteringEnabled(True)

    def filterAcceptsRow(self, source_row: int, source_parent) -> bool:
        if not self.query:
            return True
        model = self.sourceModel()
        index = model.index(source_row, 0, source_parent)
        if not index.isValid() or model.isDir(index):
            return True
        return self.query in model.fileName(index).lower()


class _DataTreeView(QTreeView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._on_resize = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._on_resize is not None:
            self._on_resize()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            index = self.currentIndex()
            if index.isValid() and self.model() is not None and self.model().hasChildren(index):
                if key == Qt.Key.Key_Right and not self.isExpanded(index):
                    self.expand(index)
                    event.accept()
                    return
                if key == Qt.Key.Key_Left and self.isExpanded(index):
                    self.collapse(index)
                    event.accept()
                    return
            if key == Qt.Key.Key_Left and index.isValid():
                parent = index.parent()
                root = self.rootIndex()
                if parent.isValid() and parent != root:
                    if self.isExpanded(parent):
                        self.collapse(parent)
                    self.setCurrentIndex(parent)
                    event.accept()
                    return
        super().keyPressEvent(event)


# 맥 한글 입력기는 글자 키를 Key_A로 넘기지 않는다. 하드웨어 키 코드로 받는다.
_MAC_PLAIN_KEYS = {
    0x00: "auto",
    0x02: "draw",
    0x09: "select",
    0x0E: "status",
    0x0F: "remove_vertex",
    0x12: "empty",
    0x13: "occupied",
    0x14: "unknown",
    0x15: "occlusion",
    0x35: "cancel",
}
_QT_PLAIN_KEYS = {
    Qt.Key.Key_A: "auto",
    Qt.Key.Key_D: "draw",
    Qt.Key.Key_V: "select",
    Qt.Key.Key_E: "status",
    Qt.Key.Key_R: "remove_vertex",
    Qt.Key.Key_1: "empty",
    Qt.Key.Key_2: "occupied",
    Qt.Key.Key_3: "unknown",
    Qt.Key.Key_4: "occlusion",
    Qt.Key.Key_Escape: "cancel",
}


class AnnotatorPage(QWidget):
    status_message = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        ANNOT_DIR.mkdir(parents=True, exist_ok=True)
        self.current_path: str | None = None
        self.canvas = Canvas()
        self.canvas.changed.connect(self._on_canvas_changed)
        self.canvas.selection_changed.connect(self._refresh_inspector)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.timeout.connect(self._autosave)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.toolbar = QToolBar()
        self.toolbar.setMovable(False)
        self.mode_box = QComboBox()
        self.mode_box.addItems(["그리기 (D)", "선택/이동 (V)", "상태변경 (E)"])
        self.mode_box.currentIndexChanged.connect(self._mode_changed)
        self.toolbar.addWidget(self.mode_box)
        self.target_box = QComboBox()
        self.target_box.addItems(["차 없는 칸", "차 있는 칸", "가림"])
        self.target_box.currentIndexChanged.connect(self._target_changed)
        self.toolbar.addWidget(self.target_box)
        for text, slot in [
            ("닫기 (Space)", self.canvas.close_draft), ("복사", self._copy),
            ("붙여넣기", self._paste), ("색인 삭제", self._delete_selected_polygon),
            ("맞춤", self.canvas.fit), ("자동색인 (A)", self._auto_annotate),
            ("폴더 칸 적용", self._apply_folder_polygons),
            ("저장", self.save_current),
            ("실행 취소", self._undo), ("다시 실행", self._redo),
        ]:
            self.toolbar.addAction(text, slot)
        root.addWidget(self.toolbar)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(8)
        side_layout.addWidget(QLabel("data"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("이름 검색")
        self.search.textChanged.connect(self._filter_files)
        side_layout.addWidget(self.search)
        self.file_stats = QLabel("폴더를 선택하면 사진 장수가 표시됩니다")
        self.file_stats.setWordWrap(True)
        self.file_stats.setStyleSheet("color:#dbe7f5;font-weight:600;padding:6px 0;")
        side_layout.addWidget(self.file_stats)
        self.fs_model = _AnnotatedFsModel(self)
        self.fs_model.setFilter(QDir.Filter.AllDirs | QDir.Filter.Files | QDir.Filter.NoDotAndDotDot)
        root_index = self.fs_model.setRootPath(str(DATA_DIR))
        self.file_proxy = _NameFilterProxy(self)
        self.file_proxy.setSourceModel(self.fs_model)
        self.file_tree = _DataTreeView()
        self.file_tree.setModel(self.file_proxy)
        self.file_tree.setUniformRowHeights(True)
        self.file_tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.file_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.file_tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.file_tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.file_tree.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.file_tree.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.file_tree.setMinimumWidth(0)
        # 헤더를 숨기면 가로 스크롤 범위가 생기지 않는다. 높이를 0으로 둔다.
        self.file_tree.setHeaderHidden(False)
        header = self.file_tree.header()
        header.setFixedHeight(0)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        for col in (1, 2, 3):
            self.file_tree.hideColumn(col)
        self.file_tree.setRootIndex(self.file_proxy.mapFromSource(root_index))
        self.file_tree.clicked.connect(self._open_tree_index)
        self.file_tree.selectionModel().currentChanged.connect(self._on_tree_current_changed)
        self._scroll_passes = 0
        self._fitting_column = False
        self.file_tree.expanded.connect(self._on_tree_expanded)
        self.file_tree.collapsed.connect(self._schedule_fit_tree_column)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_tree_column)
        self.file_tree._on_resize = self._schedule_fit_tree_column
        self.fs_model.directoryLoaded.connect(self._on_directory_loaded)
        self.fs_model.directoryLoaded.connect(self._schedule_fit_tree_column)
        side_layout.addWidget(self.file_tree, 1)
        side_layout.addWidget(QLabel("폴리곤"))
        self.vertex_label = QLabel()
        self.vertex_label.setWordWrap(True)
        self.vertex_label.setStyleSheet("color:#ffd60a;font-weight:600;padding:2px 0;")
        side_layout.addWidget(self.vertex_label)
        self.poly_list = QListWidget()
        self.poly_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._updating_poly_list = False
        self.poly_list.itemSelectionChanged.connect(self._on_poly_selection)
        side_layout.addWidget(self.poly_list)
        hint = QLabel(
            "블랙박스 Camera 폴더는 사진별로 색인을 저장 · "
            "annotations의 AI Hub JSON은 사진을 열면 색인 형식으로 바뀜 · "
            "E 로 상태 전환 · 주차칸은 꼭짓점 4개 클릭 시 자동 확정 · "
            "Space: 꼭짓점 3개 이상에서 수동 확정 · "
            "그리기 중 Ctrl을 누르면 가까운 꼭짓점에 붙음 · "
            "Backspace: 마지막 점 취소 · Esc: 전체 취소 · "
            "선택/이동(V)에서 꼭짓점 클릭 → 노란 점으로 표시, R: 그 꼭짓점 삭제 후 다음 꼭짓점 선택 · "
            "선택/이동 중 Ctrl을 누른 채 끌면 다른 칸의 가까운 꼭짓점에 붙음"
        )
        hint.setWordWrap(True)
        side_layout.addWidget(hint)
        tag_row = QHBoxLayout()
        for name, key in [("차 없음", "empty"), ("차 있음", "occupied"), ("미정", "unknown"), ("가림", "occlusion")]:
            button = QPushButton(name)
            button.clicked.connect(lambda _=False, k=key: self._use_status(k))
            tag_row.addWidget(button)
        side_layout.addLayout(tag_row)

        splitter = QSplitter()
        splitter.addWidget(self.canvas)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)
        self._bind_shortcuts()
        self._filter_files("")
        self._refresh_inspector()

    def _bind_shortcuts(self):
        if sys.platform == "darwin":
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
        else:
            QShortcut(QKeySequence("A"), self, activated=self._auto_annotate)
            QShortcut(QKeySequence("D"), self, activated=lambda: self.mode_box.setCurrentIndex(0))
            QShortcut(QKeySequence("V"), self, activated=lambda: self.mode_box.setCurrentIndex(1))
            QShortcut(QKeySequence("E"), self, activated=lambda: self.mode_box.setCurrentIndex(2))
            QShortcut(QKeySequence("R"), self, activated=self._delete_selected_vertex)
            QShortcut(QKeySequence("1"), self, activated=lambda: self._use_status("empty"))
            QShortcut(QKeySequence("2"), self, activated=lambda: self._use_status("occupied"))
            QShortcut(QKeySequence("3"), self, activated=lambda: self._use_status("unknown"))
            QShortcut(QKeySequence("4"), self, activated=lambda: self._use_status("occlusion"))
            QShortcut(QKeySequence("Esc"), self, activated=self._cancel_draft)
        space = QShortcut(QKeySequence(Qt.Key.Key_Space), self.canvas)
        space.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        space.activated.connect(self.canvas.close_draft)
        backspace = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self.canvas)
        backspace.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        backspace.activated.connect(self.canvas.undo_last_draft_point)
        QShortcut(QKeySequence("Ctrl+C"), self, activated=self._copy)
        QShortcut(QKeySequence("Ctrl+V"), self, activated=self._paste)
        for widget in (self.canvas, self.poly_list):
            shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._delete_selected_polygon)
        file_delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.file_tree)
        file_delete.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        file_delete.activated.connect(self._delete_selected_file)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self._delete_selected_file)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_current)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self._undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self._redo)

    def eventFilter(self, watched, event):
        # 앱 전체에 건 필터라 이 페이지가 지워진 뒤에도 불릴 수 있다. 그때 예외가 나면 PyQt가 앱을 죽인다.
        try:
            if event.type() == QEvent.Type.KeyPress and self._mac_plain_shortcut(event):
                return True
            return super().eventFilter(watched, event)
        except RuntimeError:
            return False

    def _mac_plain_shortcut(self, event) -> bool:
        if not self.isVisible() or event.isAutoRepeat():
            return False
        mods = event.modifiers() & (
            Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        if mods:
            return False
        focus = QApplication.focusWidget()
        if isinstance(focus, QLineEdit):
            return False
        widget = focus
        while widget is not None:
            if isinstance(widget, QComboBox) and widget.view().isVisible():
                return False
            widget = widget.parentWidget()
        action = _MAC_PLAIN_KEYS.get(event.nativeVirtualKey()) or _QT_PLAIN_KEYS.get(event.key())
        if action is None:
            return False
        self._run_plain_shortcut(action)
        return True

    def _run_plain_shortcut(self, action: str):
        if action == "auto":
            self._auto_annotate()
        elif action == "draw":
            self.mode_box.setCurrentIndex(0)
        elif action == "select":
            self.mode_box.setCurrentIndex(1)
        elif action == "status":
            self.mode_box.setCurrentIndex(2)
        elif action == "cancel":
            self._cancel_draft()
        elif action == "remove_vertex":
            self._delete_selected_vertex()
        else:
            self._use_status(action)

    def _mode_changed(self, index: int):
        self.canvas.mode = {0: "draw", 1: "select"}.get(index, "toggle")
        self.canvas.setCursor(
            Qt.CursorShape.PointingHandCursor if self.canvas.mode == "toggle" else Qt.CursorShape.ArrowCursor
        )

    def _apply_target(self, index: int):
        if index == 2:
            self.canvas.draw_label = "occlusion"
            self.canvas.draw_status = "occlusion"
            self.canvas.assign_tag = "occlusion"
            return
        self.canvas.draw_label = "parking_space"
        occupied = index == 1
        self.canvas.draw_status = "occupied" if occupied else "not occupied"
        self.canvas.assign_tag = "occupied" if occupied else "empty"

    def _target_changed(self, index: int):
        self._apply_target(index)
        self.canvas.apply_assign()

    def _use_status(self, tag: str):
        self.canvas.assign_tag = tag
        index = {"empty": 0, "occupied": 1, "occlusion": 2}.get(tag)
        if index is not None:
            self.target_box.blockSignals(True)
            self.target_box.setCurrentIndex(index)
            self.target_box.blockSignals(False)
            self._apply_target(index)
        self.canvas.set_occupancy(tag)

    def _on_canvas_changed(self):
        self._refresh_inspector()
        self._autosave_timer.start(150)

    def _autosave(self):
        if self.current_path and self.canvas.dirty:
            self.save_current()

    def _flush_autosave(self):
        self._autosave_timer.stop()
        self._autosave()

    def _undo(self):
        if self.canvas.undo():
            self.status_message.emit("실행 취소")

    def _redo(self):
        if self.canvas.redo():
            self.status_message.emit("다시 실행")

    def _cancel_draft(self):
        self.canvas.draft.clear()
        self.canvas.update()

    def _on_tree_expanded(self, _index):
        self._scroll_passes = 1
        self._schedule_fit_tree_column()

    def _schedule_fit_tree_column(self, *_args):
        self._fit_timer.start(40)

    def _fit_tree_column(self):
        view = self.file_tree
        model = view.model()
        if model is None or self._fitting_column:
            return
        self._fitting_column = True
        try:
            metrics = view.fontMetrics()
            indent = max(view.indentation(), 1)
            max_width = 0
            index = model.index(0, 0, view.rootIndex())
            seen = 0
            while index.isValid() and seen < 2500:
                text = model.data(index, Qt.ItemDataRole.DisplayRole)
                depth = 1
                parent = index.parent()
                root = view.rootIndex()
                while parent.isValid() and parent != root:
                    depth += 1
                    parent = parent.parent()
                    if depth > 64:
                        break
                text_w = metrics.horizontalAdvance(text if isinstance(text, str) else "")
                width = depth * indent + text_w + 56
                if width > max_width:
                    max_width = width
                index = view.indexBelow(index)
                seen += 1
            target = max(max_width, view.viewport().width())
            if view.columnWidth(0) != target:
                view.setColumnWidth(0, target)
            if self._scroll_passes and view.horizontalScrollBar().maximum() > 0:
                self._scroll_passes = 0
                view.horizontalScrollBar().setValue(view.horizontalScrollBar().maximum())
        finally:
            self._fitting_column = False

    def _on_directory_loaded(self, path: str):
        if self.file_tree.rootIndex().isValid():
            return
        if Path(path).resolve() != DATA_DIR.resolve():
            return
        root = self.fs_model.index(str(DATA_DIR))
        if root.isValid():
            self.file_tree.setRootIndex(self.file_proxy.mapFromSource(root))

    def _filter_files(self, query: str):
        query = (query or "").strip().lower()
        self.file_proxy.query = query
        self.file_proxy.invalidateFilter()
        self._update_folder_photo_count()

    def _count_images_in_folder(self, folder: Path) -> int:
        return sum(
            1
            for _, _, filenames in os.walk(folder)
            for name in filenames
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS
        )

    def _update_folder_photo_count(self, proxy_index=None):
        query = (self.search.text() or "").strip()
        if proxy_index is None:
            proxy_index = self.file_tree.currentIndex()
        folder: Path | None = None
        if proxy_index.isValid():
            source = self.file_proxy.mapToSource(proxy_index)
            if source.isValid():
                path = Path(self.fs_model.filePath(source))
                folder = path if self.fs_model.isDir(source) else path.parent
        if folder is None or not folder.exists():
            folder = DATA_DIR
        count = self._count_images_in_folder(folder)
        try:
            rel = folder.resolve().relative_to(DATA_DIR.resolve()).as_posix() or "."
        except (OSError, ValueError):
            rel = folder.name or "data"
        text = f"{rel} · 사진 {count}장"
        if query:
            text = f"{text} · 검색: {query}"
        self.file_stats.setText(text)

    def _on_tree_current_changed(self, current, _previous):
        self._reveal_tree_index(current)
        self._update_folder_photo_count(current)
        self._open_tree_index(current)

    def _reveal_tree_index(self, proxy_index):
        view = self.file_tree
        if not proxy_index.isValid():
            return
        view.scrollTo(proxy_index, QAbstractItemView.ScrollHint.EnsureVisible)
        rect = view.visualRect(proxy_index)
        if not rect.isValid():
            return
        bar = view.horizontalScrollBar()
        viewport_w = view.viewport().width()
        if rect.right() > viewport_w:
            bar.setValue(min(bar.maximum(), bar.value() + rect.right() - viewport_w + 12))
        elif rect.left() < 0:
            bar.setValue(max(0, bar.value() + rect.left() - 12))

    def _open_tree_index(self, proxy_index):
        if not proxy_index.isValid():
            return
        index = self.file_proxy.mapToSource(proxy_index)
        if not index.isValid() or self.fs_model.isDir(index):
            return
        path = Path(self.fs_model.filePath(index))
        if path.suffix.lower() not in IMAGE_EXTS:
            return
        try:
            rel = path.resolve().relative_to(DATA_DIR.resolve()).as_posix()
        except (OSError, ValueError):
            return
        self.open_image(rel)

    def _image_rel(self, proxy_index) -> str | None:
        source = self.file_proxy.mapToSource(proxy_index)
        if not source.isValid() or self.fs_model.isDir(source):
            return None
        path = Path(self.fs_model.filePath(source))
        if path.suffix.lower() not in IMAGE_EXTS:
            return None
        try:
            return path.resolve().relative_to(DATA_DIR.resolve()).as_posix()
        except (OSError, ValueError):
            return None

    def _neighbor_image_rel(self, index, deleted: Path) -> str | None:
        deleted_res = deleted.resolve()
        for step in (self.file_tree.indexBelow, self.file_tree.indexAbove):
            cursor = index
            for _ in range(40):
                cursor = step(cursor)
                if not cursor.isValid():
                    break
                rel = self._image_rel(cursor)
                if rel and (DATA_DIR / rel).resolve() != deleted_res:
                    return rel
        return None

    def _delete_selected_polygon(self):
        if not self.canvas.selected_ids and not self.canvas.selected_id:
            self.status_message.emit("선택된 색인이 없습니다")
            return
        self.canvas.delete_selected()
        self.status_message.emit("색인 삭제")

    def _delete_selected_vertex(self):
        result = self.canvas.delete_selected_vertex()
        if result == "none":
            self.status_message.emit("선택된 꼭짓점이 없습니다 · 선택/이동(V)에서 꼭짓점을 클릭하세요")
        elif result == "too_few":
            self.status_message.emit("꼭짓점이 3개뿐이라 지울 수 없습니다 · 폴리곤째 지우려면 Delete")
        else:
            self.status_message.emit("꼭짓점 삭제 · Ctrl+Z로 복구")

    def _delete_selected_file(self):
        index = self.file_tree.currentIndex()
        if not index.isValid():
            self.status_message.emit("삭제할 이미지를 탐색기에서 선택하세요")
            return
        source = self.file_proxy.mapToSource(index)
        if not source.isValid() or self.fs_model.isDir(source):
            self.status_message.emit("폴더는 삭제할 수 없습니다")
            return
        path = Path(self.fs_model.filePath(source))
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            self.status_message.emit("이미지 파일만 삭제할 수 있습니다")
            return
        try:
            rel = path.resolve().relative_to(DATA_DIR.resolve()).as_posix()
        except (OSError, ValueError):
            return
        next_rel = self._neighbor_image_rel(index, path)
        self._autosave_timer.stop()
        self.canvas._dirty = False
        self.current_path = None
        try:
            path.unlink()
        except OSError as exc:
            self.status_message.emit(f"삭제 실패: {exc}")
            return
        ann = annot_path(Path(rel))
        if ann.is_file() and not shares_folder_annotation(rel):
            try:
                ann.unlink()
            except OSError:
                pass
        self.status_message.emit(f"삭제됨: {rel}")
        if next_rel:
            try:
                self.open_image(next_rel)
            except Exception as exc:
                self.status_message.emit(f"삭제됨: {rel} / 다음 이미지 열기 실패: {exc}")
            self._update_folder_photo_count()
            return
        self.canvas.image = None
        self.canvas.polygons.clear()
        self.canvas.selected_id = None
        self.canvas.selected_ids = set()
        self.canvas.update()
        self._refresh_inspector()
        self._update_folder_photo_count()

    def confirm_leave(self) -> bool:
        self._flush_autosave()
        return True

    def open_image(self, rel: str):
        if rel == self.current_path:
            return
        if not self.confirm_leave():
            return
        needs_convert = annotation_needs_aihub_convert(rel)
        try:
            polygons = load_annotation(rel)
        except json.JSONDecodeError:
            self.status_message.emit(f"색인 JSON이 깨져 있습니다: {rel}")
            return
        self.canvas.load_image(DATA_DIR / rel, polygons)
        self.current_path = rel
        if needs_convert:
            self.status_message.emit(f"AI Hub 색인을 사용 형식으로 변환함: {rel}")
            index = self.fs_model.index(str((DATA_DIR / rel).resolve()))
            if index.isValid():
                self.fs_model.dataChanged.emit(index, index, [Qt.ItemDataRole.ForegroundRole])
        else:
            self.status_message.emit(f"불러옴: {rel}")
        self._refresh_inspector()

    def _open_frame_bgr(self):
        """색인에 이미 떠 있는 사진을 모델 입력으로 쓴다."""
        import cv2
        import numpy as np
        from PyQt6.QtGui import QImage

        image = self.canvas.image
        if image is None or image.isNull():
            return None
        converted = image.convertToFormat(QImage.Format.Format_RGB888)
        width, height = converted.width(), converted.height()
        pointer = converted.bits()
        pointer.setsize(converted.sizeInBytes())
        raw = np.frombuffer(pointer, dtype=np.uint8).reshape(height, converted.bytesPerLine())
        rgb = raw[:, : width * 3].reshape(height, width, 3)
        return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)

    def _auto_annotate(self):
        if self.canvas.image is None or self.canvas.image.isNull():
            self.status_message.emit("사진을 먼저 여세요")
            return
        from parking.app.pages.monitor import DETECTOR
        from parking.perception.live import space_polygons

        if DETECTOR.kind != "occupancy":
            self.status_message.emit("왼쪽에서 주차칸 모델을 선택하세요")
            return
        image = self._open_frame_bgr()
        if image is None:
            self.status_message.emit("열린 사진을 모델에 넘기지 못했습니다")
            return
        self.status_message.emit(f"자동색인 중: {DETECTOR.label}")
        boxes = DETECTOR.predict_spaces(image)
        polygons = space_polygons(image, boxes)
        count = self.canvas.replace_with_polygons(polygons)
        self.status_message.emit(
            f"자동색인 {count}개 · 실행 취소로 이전 칸 복구 · {DETECTOR.label}"
            if count
            else "모델이 찾은 칸 없음 · 실행 취소로 이전 칸 복구"
        )

    def _apply_folder_polygons(self):
        if not self.current_path:
            self.status_message.emit("사진을 먼저 여세요")
            return
        if not supports_folder_apply(self.current_path):
            self.status_message.emit("cctv_image, camera숫자, 블랙박스 Camera 폴더에서 적용할 수 있습니다")
            return
        polygons = self.canvas.export_polygons()
        if not polygons:
            polygons = polygons_from_folder_layout(self.current_path)
        if not polygons:
            self.status_message.emit("이 폴더에 적용할 칸이 없습니다. 한 장에서 칸을 먼저 그리세요")
            return
        try:
            applied = apply_folder_annotations(self.current_path, polygons)
        except (OSError, ValueError) as exc:
            self.status_message.emit(f"폴더 칸 적용 실패: {exc}")
            return
        if not applied:
            self.status_message.emit("폴더에 적용할 주차칸이 있는 사진을 여세요")
            return
        self.canvas.replace_polygons(polygons)
        self.canvas._dirty = False
        self._autosave_timer.stop()
        for rel in applied:
            index = self.fs_model.index(str((DATA_DIR / rel).resolve()))
            if index.isValid():
                self.fs_model.dataChanged.emit(index, index, [Qt.ItemDataRole.ForegroundRole])
        self.status_message.emit(f"사진 {len(applied)}장에 폴더 칸 적용")

    def save_current(self):
        if not self.current_path:
            return
        save_annotation(self.current_path, self.canvas.export_polygons())
        self.canvas._dirty = False
        self.status_message.emit("data/annotations에 저장됨")
        index = self.fs_model.index(str((DATA_DIR / self.current_path).resolve()))
        if index.isValid():
            self.fs_model.dataChanged.emit(index, index, [Qt.ItemDataRole.ForegroundRole])

    def _polygon_title(self, index: int, polygon: dict) -> str:
        state = "occlusion" if polygon.get("label") == "occlusion" or "occlusion" in polygon.get("tags", []) else occupancy_of(polygon["tags"])
        state_name = {"empty": "차 없음", "occupied": "차 있음", "unknown": "미정", "occlusion": "가림"}.get(state, state)
        source = polygon.get("source_name")
        title = f"{state_name}/{source}" if source else state_name
        return f"#{index + 1}  {title}  ({len(polygon['points'])}개 꼭짓점)"

    def _refresh_inspector(self):
        self._updating_poly_list = True
        self.poly_list.clear()
        for index, polygon in enumerate(self.canvas.polygons):
            item = QListWidgetItem(self._polygon_title(index, polygon))
            item.setData(Qt.ItemDataRole.UserRole, polygon["id"])
            self.poly_list.addItem(item)
            if polygon["id"] in self.canvas.selected_ids or polygon["id"] == self.canvas.selected_id:
                item.setSelected(True)
        self._updating_poly_list = False
        self._update_vertex_label()

    def _update_vertex_label(self):
        """R 삭제 대상인 꼭짓점 1개를 라벨에 표시한다."""
        index = self.canvas.selected_vertex_index()
        number = self.canvas.primary_number()
        if index is None or number is None:
            self.vertex_label.setText("선택 꼭짓점: 없음")
            return
        total = len(self.canvas.selected()["points"])
        self.vertex_label.setText(
            f"선택 꼭짓점: 폴리곤 #{number}의 {index + 1}/{total}번 · R로 삭제"
        )

    def _on_poly_selection(self):
        if self._updating_poly_list:
            return
        ids = [item.data(Qt.ItemDataRole.UserRole) for item in self.poly_list.selectedItems()]
        self.canvas.selected_ids = set(ids)
        self.canvas.selected_id = ids[-1] if ids else None
        if len(ids) > 1:
            self.canvas.apply_assign()
        self._update_vertex_label()
        self.canvas.update()

    def _copy(self):
        count = self.canvas.copy_selected()
        self.status_message.emit(f"{count}개 복사됨" if count else "선택된 폴리곤 없음")

    def _paste(self):
        count = self.canvas.paste_clipboard()
        self.status_message.emit(f"{count}개 붙여넣음" if count else "클립보드가 비어 있음")
