"""Offline grouped help browser; never opens external links or starts workflows."""

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSplitter,
    QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from src.ui.help_content import CHAPTERS, CHAPTER_BY_KEY, normalise
from src.ui.theme import get_theme_manager


class HelpDialog(QDialog):
    def __init__(self, chapter="quickstart", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Справка Forecaster")
        self.resize(1020, 700)
        self.setMinimumSize(620, 420)
        self.current_chapter = None
        root = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск по названиям и содержимому глав…")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Введите слова для отбора глав. Ctrl+F — перейти к поиску.")
        root.addWidget(self.search)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.contents = QTreeWidget()
        self.contents.setHeaderLabel("Содержание")
        self.contents.setMinimumWidth(210)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.setToolTip("Ссылки открывают другие главы справки. Esc — закрыть справку.")
        splitter.addWidget(self.contents)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([270, 730])
        root.addWidget(splitter, 1)
        footer = QHBoxLayout()
        self.result_label = QLabel()
        self.result_label.setProperty("muted", True)
        footer.addWidget(self.result_label)
        footer.addStretch()
        close = QPushButton("Закрыть")
        close.setToolTip("Закрыть только справку, не изменяя проект.")
        close.clicked.connect(self.close)
        footer.addWidget(close)
        root.addLayout(footer)
        self._groups = {}
        self._items = {}
        for entry in CHAPTERS:
            if entry.group not in self._groups:
                group = QTreeWidgetItem(self.contents, [entry.group])
                group.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self._groups[entry.group] = group
            item = QTreeWidgetItem(self._groups[entry.group], [entry.title])
            item.setToolTip(0, entry.title)
            item.setData(0, Qt.ItemDataRole.UserRole, entry.key)
            self._items[entry.key] = item
        self.contents.expandAll()
        self.contents.currentItemChanged.connect(self._selected)
        self.search.textChanged.connect(self._filter)
        self.browser.anchorClicked.connect(self._follow_link)
        self._find_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self._find_shortcut.activated.connect(self.search.setFocus)
        self._f1_shortcut = QShortcut(QKeySequence("F1"), self)
        self._f1_shortcut.activated.connect(self.search.setFocus)
        manager = get_theme_manager()
        self._theme = manager
        if manager:
            manager.changed.connect(self._theme_changed)
        self.show_chapter(chapter)

    def show_chapter(self, key):
        if key not in CHAPTER_BY_KEY:
            raise ValueError(f"Unknown help chapter: {key}")
        self.search.clear()
        self.contents.setCurrentItem(self._items[key])
        self.contents.scrollToItem(self._items[key])
        self._render(key)
        self.result_label.setText(f"Глав: {len(CHAPTERS)}")

    def _selected(self, item, _previous):
        if item:
            key = item.data(0, Qt.ItemDataRole.UserRole)
            if key:
                self._render(key)

    def _render(self, key):
        chapter = CHAPTER_BY_KEY[key]
        self.current_chapter = key
        if self._theme:
            c = self._theme.colors
            self.browser.document().setDefaultStyleSheet(
                f"body {{ color: {c['text']}; }} "
                f"a {{ color: {'#00cfa3' if self._theme.effective == 'dark' else '#00795e'}; }} "
                "h1 { font-size: 19pt; margin-bottom: 14px; } "
                "h2 { font-size: 12pt; margin-top: 16px; } "
                "p, li { line-height: 135%; } li { margin-bottom: 6px; }"
            )
        self.browser.setHtml(f"<h1>{escape(chapter.title)}</h1>{chapter.html}")
        self.browser.verticalScrollBar().setValue(0)

    def _filter(self, query):
        words = normalise(query).split()
        visible = []
        for entry in CHAPTERS:
            match = all(word in entry.search_text for word in words)
            self._items[entry.key].setHidden(not match)
            if match:
                visible.append(entry.key)
        for group in self._groups.values():
            group.setHidden(all(group.child(i).isHidden() for i in range(group.childCount())))
        self.contents.expandAll()
        self.result_label.setText(f"Найдено глав: {len(visible)}")
        if not visible:
            self.current_chapter = None
            self.browser.setHtml("<h1>Ничего не найдено</h1><p>Измените запрос или очистите строку поиска.</p>")
        elif self.current_chapter not in visible:
            self.contents.setCurrentItem(self._items[visible[0]])
            self._render(visible[0])

    def _follow_link(self, url):
        if url.scheme() == "help" and url.path() in CHAPTER_BY_KEY:
            self.show_chapter(url.path())

    def _theme_changed(self, _mode):
        # Keep the user's position when switching themes with help open.
        if self.current_chapter:
            position = self.browser.verticalScrollBar().value()
            self._render(self.current_chapter)
            self.browser.verticalScrollBar().setValue(position)
