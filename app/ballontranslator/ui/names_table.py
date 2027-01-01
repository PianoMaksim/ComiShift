"""The names table: a chapter's person names, then the sentences a changed name rewrites.

Step one lists the names, how the chapter translates them now and how later
chapters will; step two, in the same window, the sentences a changed name
rewrites, one tick each. Nothing is remembered or rewritten until 保存: the
dialog only hands back what the user decided.
"""
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Optional, Sequence

from qtpy.QtCore import QItemSelectionModel, QModelIndex, QPoint, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QKeyEvent, QPalette
from qtpy.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QStackedWidget, QStyledItemDelegate, QStyleOptionViewItem, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ballontranslator.modules.context.glossary import (
    GlossaryError, inspect_name_records, is_auto_name_marker, managed_glossary_view, parse_text_glossary,
    with_managed_glossary_records,
)
from ballontranslator.utils.chapter_glossary import CHAPTER_GLOSSARY

# The isolated embedded Python does not read PYTHONPATH.
sys.path.insert(0, os.environ['BT_PORTABLE_TOOLS'])
from name_table import (GlossarySource, Line, Name, RenamePreview, build_preview, load_memory,
                        needs_confirmation, rewrite_rich)

# The pages of the dialog.
NAMES, SENTENCES, TERMS = range(3)
# Step one: a name per row. The tick on 日文 means 记住.
JA, NOW, ZH, STATUS = range(4)
HEADERS = ('记住 · 日文', '本章现在译成', '以后译成', '这一章')
# Step two: the sentences of each change of names under a row of their own.
PICK, SOURCE, CHANGE, RERUN = range(4)
SENTENCE_HEADERS = ('改', '日文', '现在 → 改成', '')
# On a name's 日文 item: the name as found (None for a typed row), whether it was said not to be a name, its person.
NAME_ROLE = Qt.ItemDataRole.UserRole
REJECTED_ROLE = Qt.ItemDataRole.UserRole + 1
PERSON_ROLE = Qt.ItemDataRole.UserRole + 2
# On the item of the row that folds the words seen once.
FOLD_ROLE = Qt.ItemDataRole.UserRole + 3
# On a 以后译成 item: the translation kept while nothing is typed, '' when there is none.
KEEP_ROLE = Qt.ItemDataRole.UserRole + 4
# On a sentence's 改 item: its (page, box). A row heading a change of names has none.
KEY_ROLE = Qt.ItemDataRole.UserRole + 5
# What a glossary line is made of; a name holding one of these would break its line.
FORBIDDEN = ('->', '#', '\t', '\n')

STYLE = """
QDialog#NamesTable QLabel#NamesHint {{ color: {muted}; }}
QDialog#NamesTable QPushButton#NamesConfirm {{
    background: {accent}; color: white; border: none; border-radius: 5px; padding: 6px 22px; font-weight: 600;
}}
QDialog#NamesTable QPushButton#NamesConfirm:hover {{ background: {accent_hover}; }}
QDialog#NamesTable QPushButton#NamesConfirm:disabled {{ background: {line}; color: {muted}; }}
QDialog#NamesTable QPushButton#NamesTool, QDialog#NamesTable QPushButton#NamesLater {{
    border: 1px solid {line}; border-radius: 5px; padding: 5px 14px; background: transparent; color: {strong};
}}
QDialog#NamesTable QPushButton#NamesRerun {{
    border: 1px solid {line}; border-radius: 4px; padding: 2px 10px; background: transparent; color: {accent_text};
}}
QDialog#NamesTable QPushButton#NamesTool:hover, QDialog#NamesTable QPushButton#NamesLater:hover,
QDialog#NamesTable QPushButton#NamesRerun:hover {{
    border-color: {accent_text}; color: {accent_text};
}}
QDialog#NamesTable QPushButton#NamesTool:disabled, QDialog#NamesTable QPushButton#NamesLater:disabled,
QDialog#NamesTable QPushButton#NamesRerun:disabled {{ color: {muted}; }}
QDialog#NamesTable QTableWidget::indicator {{
    width: 11px; height: 11px; border: 1px solid {muted}; border-radius: 3px; background: transparent;
}}
QDialog#NamesTable QTableWidget::indicator:hover {{ border-color: {accent_text}; }}
QDialog#NamesTable QTableWidget::indicator:checked {{ image: url(resources/icons/checkbox_checked.svg); }}
QDialog#NamesTable QTableWidget::indicator:indeterminate {{ border-color: {accent_text}; background: {accent_soft}; }}
"""


@dataclass
class Decision:
    """What the user saved in the names table.

    ``confirmed`` holds the ticked names with their translations and ``people``
    the person number of each; ``rejected`` the words said not to be names;
    ``glossary`` the chapter's glossary when the user rewrote it. ``shown`` are
    the sentences step two listed, ``approved`` the (page, box) of the ticked
    ones and ``rewritten`` the new translation of those translated again.

    >>> Decision({'夢子': '梦子'}, {'夢子': 1}).approved
    frozenset()
    """
    confirmed: dict[str, str]
    people: dict[str, int]
    rejected: set[str] = field(default_factory=set)
    glossary: Optional[str] = None
    approved: frozenset[tuple[str, int]] = frozenset()
    shown: list[RenamePreview] = field(default_factory=list)
    rewritten: dict[tuple[str, int], str] = field(default_factory=dict)
    original_glossary: Optional[GlossarySource] = None
    accepted: frozenset[tuple[str, int]] = frozenset()
    reviewed: frozenset[str] = frozenset()


def plain_reason(row: RenamePreview, spellings: dict[str, str]) -> str:
    """Why a sentence is not changed by itself, in the user's words; ``spellings`` are the names' current translations.

    >>> row = RenamePreview('1.png', 1, '夢子が', '那孩子', '', '旧译名不能可靠定位，请核对原文',
    ...                     (('夢子', '由梅子'),), '', '')
    >>> plain_reason(row, {'夢子': '梦子'})
    '译文里没有「梦子」'
    """
    reason = row.reason
    found = {ja for ja, _, _ in row.hits}
    if reason.startswith('旧译名不能可靠定位'):
        missing = [ja for ja, _ in row.targets if ja not in found]
        if missing:
            return f'译文里没有「{spellings[missing[0]]}」' if spellings.get(missing[0]) else '译文里找不到这个名字'
        return '不确定译文里哪个词是这个名字'
    if reason.startswith('原文中也有同形普通名词'):
        return f'这里的「{row.hits[0][2]}」可能是普通词，不一定指人' if row.hits else '可能是普通词，不一定指人'
    if reason.startswith('原文中「') and '像普通词' in reason:
        return '原文' + reason[len('原文中'):reason.index('像普通词')] + '像普通词，不一定指人'
    if reason.startswith('旧译名出现次数超过原文'):
        return '这个词在译文里出现的次数比原文多，分不清哪个是人名'
    if reason.startswith('几个替换范围重叠'):
        return '几个名字挨在一起，没法自动改'
    if reason.startswith('富文本和译文范围不一致'):
        return '这句的字体格式比较特殊，没法自动改'
    if reason.startswith(('原句、格式或复核依据已改变', '复核期间本句已被编辑', '复核依据已变化')):
        return '这句后来改过'
    if reason.startswith('上次的替换位置无法验证'):
        return '确认不了上次要改的位置'
    if reason.startswith('重翻的译文'):
        return '重翻的译文和这个框的格式对不上'
    return reason


class KeepDelegate(QStyledItemDelegate):
    """Show an empty 以后译成 as 不变 with the translation it keeps, in a muted colour."""

    def __init__(self, muted: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.muted = QColor(muted)

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().initStyleOption(option, index)
        if option.text:
            return
        kept = index.data(KEEP_ROLE)
        option.text = f'不变 · {kept}' if kept else '双击填写'
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            option.palette.setColor(group, QPalette.ColorRole.Text, self.muted)

    def createEditor(self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex) -> QWidget:
        editor = super().createEditor(parent, option, index)
        if isinstance(editor, QLineEdit):
            kept = index.data(KEEP_ROLE)
            editor.setPlaceholderText(f'留空就是不变（{kept}）' if kept else '中文译名')
        return editor


class NamesTable(QDialog):
    """A chapter's names, then the sentences changing them rewrites, in one window.

    ``decision`` is set only when the user saves.
    """
    # (page, box): translate this sentence again with the names chosen in step one.
    retranslate_requested = Signal(str, int)

    def __init__(self, title: str, lines: list[Line], names: list[Name], glossary: str | GlossarySource, colours: dict,
                 parent: Optional[QWidget] = None, *, previous: Optional[dict] = None,
                 pages: Sequence[str] = ()) -> None:
        super().__init__(parent)
        self.setObjectName('NamesTable')
        self.setWindowTitle('人名表')
        self.setStyleSheet(STYLE.format(**colours))
        self.resize(940, 640)
        self.lines = lines
        self.names = names
        self.by_ja = {name.ja: name for name in names}
        self.colours = colours
        # (page, box) -> the (name, translation) pairs left unchanged there at an earlier save.
        self.previous = previous or {}
        self.undecided = {n.ja for n in names if needs_confirmation(lines, n, self.previous)}
        self.retained = {pair for records in self.previous.values() for pair, entry in records.items()
                         if entry.get('accepted') is True}
        self.numbers = {page: number for number, page in enumerate(pages, 1)}
        self.glossary_source = glossary if isinstance(glossary, GlossarySource) else None
        text = glossary.text if isinstance(glossary, GlossarySource) else glossary
        glossary_body, self.glossary_originals, self.glossary_protected = inspect_name_records(text)
        self.decision: Optional[Decision] = None
        # Step one's choices while step two is on show, and step two's sentences.
        self.pending: Optional[Decision] = None
        self.pending_terms = ''
        self.shown: dict[tuple[str, int], RenamePreview] = {}
        self.rerun_buttons: dict[tuple[str, int], QPushButton] = {}
        # Sentences translated again with the pending names, and why one could not be.
        self.rewritten: dict[tuple[str, int], str] = {}
        self.failed: dict[tuple[str, int], str] = {}
        self.running: Optional[tuple[str, int]] = None
        # None for a single request. An empty queue still has its last sentence in flight.
        self.batch: Optional[deque[tuple[str, int]]] = None
        self.batch_done = self.batch_failed = 0
        # A tick set by hand, kept while its sentence stays as it was shown.
        self.picks: dict[tuple[str, int], tuple[RenamePreview, bool]] = {}
        # Changing an item from code changes other items; their signals wait for it.
        self.filling = True
        self.syncing = False
        self.next_person = max((name.person for name in names), default=0) + 1

        heading = QLabel(f'「{title}」里的人名', self)
        font = heading.font()
        font.setPointSizeF(font.pointSizeF() * 1.25)
        font.setBold(True)
        heading.setFont(font)
        self.steps = QLabel(self)
        top = QHBoxLayout()
        top.addWidget(heading)
        top.addStretch()
        top.addWidget(self.steps)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self.names_page())
        self.stack.addWidget(self.sentences_page())
        self.stack.addWidget(self.terms_page(glossary_body))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(self.stack, 1)
        self.filling = False
        self.refresh_status()
        self.show_tools()
        self.show_page(NAMES)
        # Keyboard focus marks a current cell: a tick box rather than the fold row, and nothing typed by
        # accident can change it.
        rows = self.name_rows()
        if rows:
            self.table.setCurrentCell(rows[0], JA, QItemSelectionModel.SelectionFlag.NoUpdate)

    # ----- pages -------------------------------------------------------------------

    def hint(self, text: str, parent: QWidget) -> QLabel:
        label = QLabel(text, parent)
        label.setObjectName('NamesHint')
        label.setWordWrap(True)
        return label

    def button(self, text: str, name: str, parent: QWidget) -> QPushButton:
        button = QPushButton(text, parent)
        button.setObjectName(name)
        # Enter belongs to the page's main button only.
        button.setAutoDefault(False)
        return button

    def names_page(self) -> QWidget:
        page = QWidget(self)
        self.table = table = QTableWidget(0, len(HEADERS), page)
        table.setHorizontalHeaderLabels(HEADERS)
        table.verticalHeader().hide()
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.SelectedClicked
                              | QAbstractItemView.EditTrigger.EditKeyPressed | QAbstractItemView.EditTrigger.AnyKeyPressed)
        table.setWordWrap(False)
        table.setItemDelegateForColumn(ZH, KeepDelegate(self.colours['muted'], table))
        header = table.horizontalHeader()
        for column, width in ((JA, 138), (NOW, 220), (ZH, 155)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            table.setColumnWidth(column, width)
        header.setSectionResizeMode(STATUS, QHeaderView.ResizeMode.Stretch)
        once = []
        # Names to decide on first: new ones and ones this chapter translates another way.
        for name in sorted(self.names, key=lambda name: name.ja not in self.undecided):
            if name.known is None and not name.likely:
                once.append(name)
            else:
                self.add_row(name)
        if once:
            # Names seen once are mostly ordinary words; they stay folded until asked for.
            row = table.rowCount()
            table.insertRow(row)
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            item.setData(FOLD_ROLE, True)
            item.setForeground(QBrush(QColor(self.colours['accent_text'])))
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            table.setItem(row, JA, item)
            table.setSpan(row, 0, 1, len(HEADERS))
            for name in once:
                self.add_row(name, once=True)
            self.fold(True)
        table.cellClicked.connect(self.on_cell_clicked)
        table.itemChanged.connect(self.on_item_changed)
        table.itemSelectionChanged.connect(self.show_tools)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self.on_context_menu)

        self.more = more = QMenu(self)
        self.reject_action = more.addAction('不是人名（再点一次取消）')
        self.reject_action.triggered.connect(self.on_reject)
        self.same_action = more.addAction('选中的是同一个人')
        self.same_action.setToolTip('姓和名、爱称和本名：选中几行后点这里，它们记成同一个人')
        self.same_action.triggered.connect(self.on_same)
        self.apart_action = more.addAction('拆开，各算各的人')
        self.apart_action.triggered.connect(self.on_apart)
        more.addSeparator()
        more.addAction('加一个名字').triggered.connect(self.on_add)
        more.addAction('其他术语（地名、招式）…').triggered.connect(self.show_terms)
        more.aboutToShow.connect(self.show_tools)
        more_button = self.button('更多', 'NamesTool', page)
        more_button.setMenu(more)
        later = self.button('以后再说', 'NamesLater', page)
        later.setToolTip('什么都不记，这一章也不改')
        later.clicked.connect(self.reject)
        self.only_names = self.button('仅保存人名', 'NamesLater', page)
        self.only_names.setToolTip('只保存勾选的人名和术语，未勾的待确认项下次仍会提醒。')
        self.only_names.clicked.connect(self.save_names)
        self.include_matches = QCheckBox('也看其余句子', page)
        self.include_matches.setToolTip('同时列出勾选人名中译名一致或已确认保留的句子')
        self.include_matches.toggled.connect(self.refresh_status)
        self.next_button = self.button('下一步：核对句子', 'NamesConfirm', page)
        self.next_button.clicked.connect(self.go_on)
        buttons = QHBoxLayout()
        buttons.addWidget(more_button)
        buttons.addWidget(self.include_matches)
        buttons.addStretch()
        buttons.addWidget(later)
        buttons.addWidget(self.only_names)
        buttons.addWidget(self.next_button)

        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addWidget(self.hint('勾选要记住的名字，双击「以后译成」可改译名。点「下一步」并保存后，未勾的名字也算本章已核对。'
                                   '误识别的词可选「更多 → 不是人名」。', page))
        layout.addWidget(table, 1)
        layout.addLayout(buttons)
        return page

    def sentences_page(self) -> QWidget:
        page = QWidget(self)
        self.sentences = table = QTableWidget(0, len(SENTENCE_HEADERS), page)
        table.setHorizontalHeaderLabels(SENTENCE_HEADERS)
        table.verticalHeader().hide()
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setWordWrap(True)
        header = table.horizontalHeader()
        for column in (PICK, RERUN):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        for column in (SOURCE, CHANGE):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        # Wrapped sentences take the height their column width gives them.
        header.sectionResized.connect(self.fit_sentences)
        table.itemChanged.connect(self.on_pick_changed)

        self.back_button = self.button('上一步', 'NamesLater', page)
        self.back_button.setToolTip('回到人名，刚填的都还在')
        self.back_button.clicked.connect(self.show_names)
        self.rerun_all_button = self.button('全部重翻', 'NamesTool', page)
        self.rerun_all_button.clicked.connect(self.on_rerun_all)
        self.batch_status = QLabel(page)
        self.keep_button = self.button('确认无误，保留原译', 'NamesTool', page)
        self.keep_button.clicked.connect(self.keep_originals)
        self.save_button = self.button('保存', 'NamesConfirm', page)
        self.save_button.clicked.connect(self.save)
        buttons = QHBoxLayout()
        buttons.addWidget(self.back_button)
        buttons.addWidget(self.rerun_all_button)
        buttons.addWidget(self.batch_status)
        buttons.addStretch()
        buttons.addWidget(self.keep_button)
        buttons.addWidget(self.save_button)

        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        self.sentence_hint = self.hint('勾选要修改的句子。未勾的分歧可暂留「需检查」，也可确认保留原译，不再提醒。'
                                       '「全部重翻」只处理表中句子。', page)
        layout.addWidget(self.sentence_hint)
        self.empty_review = self.hint('没有需要核对的句子。保存后，本章人名标为已核对，未勾的名字不会记入长期人名表。', page)
        self.empty_review.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty_review, 1)
        layout.addWidget(table, 1)
        layout.addLayout(buttons)
        return page

    def terms_page(self, glossary_body: str) -> QWidget:
        page = QWidget(self)
        self.glossary = QPlainTextEdit(page)
        self.glossary.setPlaceholderText('例：桜井->樱井')
        self.glossary.setPlainText(glossary_body)
        # Compare exactly what Qt displayed. Reading a file never rewrites its storage format.
        self.glossary_before = self.glossary.toPlainText()
        back = self.button('返回人名', 'NamesLater', page)
        back.clicked.connect(self.show_names)
        buttons = QHBoxLayout()
        buttons.addWidget(back)
        buttons.addStretch()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addWidget(self.hint(f'这一章的{CHAPTER_GLOSSARY}，翻译和重翻都读它。地名、招式等其他专名在这里手写，'
                                   '每行「日文->中文」，也支持 Tab 分隔；确认的人名会自动写进来。随人名一起保存。', page))
        layout.addWidget(self.glossary, 1)
        layout.addLayout(buttons)
        return page

    def show_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        step = SENTENCES if index == SENTENCES else NAMES
        marks = []
        for label, key in (('① 人名', NAMES), ('② 句子', SENTENCES), ('③ 完成', None)):
            colour, weight = (self.colours['accent_text'], 600) if key == step else (self.colours['muted'], 400)
            marks.append(f'<span style="color:{colour}; font-weight:{weight}">{label}</span>')
        self.steps.setText('　'.join(marks))
        self.next_button.setDefault(index == NAMES and self.next_button.isEnabled())
        self.only_names.setDefault(index == NAMES and not self.next_button.isEnabled())
        self.save_button.setDefault(index == SENTENCES)
        if index == SENTENCES:
            self.fit_sentences()

    def show_names(self) -> None:
        if self.running is None:
            # The glossary may have been edited meanwhile.
            self.refresh_status()
            self.show_page(NAMES)

    def show_terms(self) -> None:
        self.show_page(TERMS)
        self.glossary.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Escape on a later page goes back a step; on the names it closes without keeping anything.
        if event.key() == Qt.Key.Key_Escape and self.stack.currentIndex() != NAMES:
            self.show_names()
            return
        super().keyPressEvent(event)

    def accept(self) -> None:
        """Go on from the page on show, as its main button does."""
        index = self.stack.currentIndex()
        if index == SENTENCES:
            self.save()
        elif index == TERMS:
            self.show_names()
        elif self.next_button.isEnabled():
            self.go_on()
        else:
            self.save_names()

    # ----- step one: the names --------------------------------------------------------

    def fold_row(self) -> Optional[int]:
        """The row folding the words seen once, None when there are none."""
        return next((row for row in range(self.table.rowCount()) if self.table.item(row, JA).data(FOLD_ROLE)), None)

    def name_rows(self) -> list[int]:
        fold = self.fold_row()
        return [row for row in range(self.table.rowCount()) if row != fold]

    def once_rows(self) -> list[int]:
        fold = self.fold_row()
        return [] if fold is None else list(range(fold + 1, self.table.rowCount()))

    def add_row(self, name: Optional[Name], once: bool = False) -> int:
        """Add a name, above the fold unless ``once``; ``None`` adds an empty row to type a name into."""
        fold = self.fold_row()
        row = self.table.rowCount() if once or fold is None else fold
        self.table.insertRow(row)
        keep = '' if name is None else name.known if name.known is not None else name.before
        fixed = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        ja = QTableWidgetItem('' if name is None else name.ja)
        ja.setFlags(fixed | Qt.ItemFlag.ItemIsUserCheckable
                    | (Qt.ItemFlag.ItemIsEditable if name is None else Qt.ItemFlag.NoItemFlags))
        # A name seen once is ticked by the user; so is one whose translation could not be found, and a
        # first translation only guessed from wording its sentences share: saving it would remember the guess.
        ticked = name is not None and keep and not once and not name.guessed and not name.reviewed
        ja.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        ja.setData(NAME_ROLE, name)
        ja.setData(REJECTED_ROLE, False)
        if name is None:
            ja.setData(PERSON_ROLE, self.next_person)
            self.next_person += 1
        else:
            ja.setData(PERSON_ROLE, name.person)
        now = QTableWidgetItem(self.found_text(name))
        now.setFlags(fixed)
        zh = QTableWidgetItem('')
        zh.setData(KEEP_ROLE, keep)
        zh.setFlags(fixed | Qt.ItemFlag.ItemIsEditable)
        zh.setToolTip('想换译名就填新的；留空就是不变' + (f'（{keep}）' if keep else ''))
        status = QTableWidgetItem()
        status.setFlags(fixed)
        if name is not None:
            example = self.example(name)
            for item in (ja, now, status):
                item.setToolTip(example)
        for column, item in ((JA, ja), (NOW, now), (ZH, zh), (STATUS, status)):
            self.table.setItem(row, column, item)
        return row

    def found_text(self, name: Optional[Name]) -> str:
        """How the chapter translates a name now, and in how many sentences the name is."""
        if name is None:
            return ''
        found = (name.before + ('' if name.sure and not name.guessed else '（推测）')) if name.before else '没找到'
        return f'{found} · 出现 {len(name.lines)} 次'

    def example(self, name: Name) -> str:
        """The first sentences the name is in, source over translation."""
        shown = [self.lines[index] for index in name.lines[:3]]
        return '\n'.join(f'{line.source}\n　→ {line.translation.strip() or "（还没有译文）"}' for line in shown)

    def translation(self, row: int) -> str:
        """What a row will be translated as: the typed translation, or the one kept when nothing is typed."""
        item = self.table.item(row, ZH)
        return item.text().strip() or item.data(KEEP_ROLE) or ''

    def fold(self, folded: bool) -> None:
        self.filling, filling = True, self.filling
        rows = self.once_rows()
        for row in rows:
            self.table.setRowHidden(row, folded)
        # Marks every Chinese font has; the smaller triangles come out as empty boxes in some.
        self.table.item(self.fold_row(), JA).setText(
            f'{"▶" if folded else "▼"} 只出现 1 次的词 · {len(rows)} 个（多半不是人名，是人名就勾上）')
        self.filling = filling

    def on_cell_clicked(self, row: int, _column: int) -> None:
        if row == self.fold_row():
            rows = self.once_rows()
            self.fold(bool(rows) and not self.table.isRowHidden(rows[0]))

    def on_item_changed(self, item: QTableWidgetItem) -> None:
        if self.filling:
            return
        row = item.row()
        ja = self.table.item(row, JA)
        self.filling = True
        try:
            if item.column() == ZH:
                typed = item.text().strip()
                if item.text() != typed or typed == item.data(KEEP_ROLE):
                    # 不变 is an empty cell: what the chapter has shows through.
                    item.setText('' if typed == item.data(KEEP_ROLE) else typed)
                if typed and not ja.data(REJECTED_ROLE):
                    # A translation typed into a row is meant to be kept.
                    ja.setCheckState(Qt.CheckState.Checked)
            elif item.column() == JA and ja.checkState() == Qt.CheckState.Checked and ja.data(REJECTED_ROLE):
                self.set_rejected(row, False)
        finally:
            self.filling = False
        self.refresh_status()

    def current_choices(self) -> dict[str, tuple[str, int]]:
        """The ticked names as filled in now with their rows, leaving out rows that could not be kept."""
        choices = {}
        for row in self.name_rows():
            item = self.table.item(row, JA)
            ja, zh = item.text().strip(), self.translation(row)
            if (item.checkState() == Qt.CheckState.Checked and not item.data(REJECTED_ROLE) and ja and zh
                    and ja not in choices and not any(mark in ja or mark in zh for mark in FORBIDDEN)):
                choices[ja] = zh, row
        return choices

    def refresh_status(self) -> None:
        """Say on every row what keeping it does to the chapter, and how many sentences step two lists."""
        choices = self.current_choices()
        confirmed = {ja: zh for ja, (zh, _) in choices.items()}
        all_rows = build_preview(self.lines, self.names, confirmed, previous=self.previous, include_matches=True)
        rows = [change for change in all_rows if not change.reference]
        counts: dict[str, list[int]] = {}
        for change in rows:
            kept = self.kept_before(change)
            for ja, zh in change.targets:
                # A sentence keeping another name on purpose is not changed by itself either, nor is one whose
                # old name may be an ordinary word there.
                slot = 2 if (ja, zh) in kept else 0 if change.can_apply and not kept and not change.doubt else 1
                counts.setdefault(ja, [0, 0, 0])[slot] += 1
        glossary = self.handwritten_terms()
        self.filling = True
        has_choice = False
        rejected = set()
        unchecked_pending = False
        for row in self.name_rows():
            text, tone = self.status_of(row, choices, counts, glossary)
            item = self.table.item(row, STATUS)
            item.setText(text)
            item.setForeground(QBrush(QColor(self.colours[tone])))
            ja = self.table.item(row, JA)
            name = ja.data(NAME_ROLE)
            if ja.checkState() == Qt.CheckState.Checked or ja.data(REJECTED_ROLE):
                has_choice = True
            if ja.data(REJECTED_ROLE) and ja.text().strip():
                rejected.add(ja.text().strip())
            pending = name is not None and name.ja in self.undecided and not ja.data(REJECTED_ROLE)
            if pending and ja.checkState() != Qt.CheckState.Checked:
                unchecked_pending = True
            now = self.table.item(row, NOW)
            found = self.found_text(name)
            now.setText(('待确认 · ' if pending else '') + found)
            now.setForeground(QBrush(QColor(self.colours['review' if pending else 'strong'])))
            if name is not None:
                now.setToolTip(now.text() + '\n' + self.example(name))
        self.filling = False
        # Showing every matching box is opt-in when there are changes. This keeps
        # “全部重翻” scoped to the suggestions unless the user explicitly expands it.
        self.include_matches.setVisible(0 < len(rows) < len(all_rows))
        self.review_all = not rows or self.include_matches.isChecked()
        current = self.glossary.toPlainText()
        count = len(all_rows) if self.review_all else len(rows)
        if not self.review_all and self.rewritten and self.pending is not None:
            # With unchanged input, preview the last legacy-cleanup answer. Only
            # go_on can ask again and discard a draft if the answer changes.
            people = {ja: self.person_of(row) for ja, (_, row) in choices.items()}
            if (confirmed == self.pending.confirmed and people == self.pending.people
                    and rejected - confirmed.keys() == self.pending.rejected
                    and (current == self.pending_terms or self.edited_glossary(current) == self.pending.glossary)):
                count += sum(row.reference and row.key in self.rewritten for row in all_rows)
        can_review = bool(count) or unchecked_pending
        self.next_button.setEnabled(can_review)
        self.next_button.setText(f'下一步：核对 {count} 句' if count else
                                 '下一步：确认本章' if unchecked_pending else '暂无句子可核对')
        self.next_button.setDefault(can_review)
        self.only_names.setDefault(not can_review)
        self.only_names.setEnabled(has_choice or current != self.glossary_before)

    def status_of(self, row: int, choices: dict[str, tuple[str, int]], counts: dict[str, list[int]],
                  glossary: dict[str, str]) -> tuple[str, str]:
        """A row's 这一章 text and the colour it is shown in; ``glossary`` holds the handwritten terms."""
        item = self.table.item(row, JA)
        name = item.data(NAME_ROLE)
        ja, zh = item.text().strip(), self.translation(row)
        if item.data(REJECTED_ROLE):
            return '不是人名，以后不再提示', 'muted'
        if item.checkState() != Qt.CheckState.Checked:
            if name is not None and name.reviewed:
                return '本章已核对，不更新记住的译名', 'muted'
            fold = self.fold_row()
            if name is not None and name.guessed and zh == name.before and (fold is None or row < fold):
                return '译名是推测的，核对没错再勾上', 'review'
            return ('没勾，不会记住' if zh else '填入译名，或选「更多 → 不是人名」'), 'muted'
        if not ja or not zh:
            return ('还没填日文' if not ja else '还没填译名'), 'review'
        if any(mark in ja or mark in zh for mark in FORBIDDEN):
            return '不能含「->」「#」或制表符', 'review'
        if choices[ja][1] != row:
            return '和上面一行的日文重复', 'review'
        apply, check, left = counts.get(ja, (0, 0, 0))
        parts = [text for count, text in ((apply, f'{apply} 句可改'), (check, f'{check} 句要你看'),
                                           (left, f'上次有 {left} 句没改')) if count]
        if not parts:
            if (ja, zh) in self.retained:
                parts.append('已确认保留原译')
            else:
                parts.append('一致，不用改' if name is not None and name.lines else '这一章不用改')
        if name is not None and name.known is not None and zh != name.known:
            parts.append(f'以前记的是「{name.known}」')
        # A handwritten line is never rewritten: translating and 重翻 keep to it.
        said = glossary.get(ja)
        if said is not None and said != zh:
            parts.append(f'术语表手写的是「{said}」，要先在「更多 → 其他术语」里改')
        others = [self.table.item(other, JA).text().strip() for other in self.name_rows()
                  if other != row and self.person_of(other) == self.person_of(row)
                  and not self.table.item(other, JA).data(REJECTED_ROLE) and self.table.item(other, JA).text().strip()]
        if others:
            parts.append('和' + '、'.join(f'「{other}」' for other in others[:2]) + ('等' if len(others) > 2 else '')
                         + '是同一个人')
        clash = said is not None and said != zh
        return ' · '.join(parts), 'review' if check or left or clash else 'accent_text' if apply else 'muted'

    def handwritten_terms(self) -> dict[str, str]:
        """The terms the glossary on show translates in lines the program did not write; none while it is invalid."""
        lines = [line for line in self.glossary.toPlainText().splitlines() if line not in self.glossary_originals]
        try:
            entries = parse_text_glossary('\n'.join(lines), CHAPTER_GLOSSARY)
        except GlossaryError:
            return {}
        return {entry.source: entry.translation for entry in entries}

    def kept_before(self, change: RenamePreview) -> list[tuple[str, str]]:
        """The (name, translation) pairs of a sentence an earlier save left unchanged in it on purpose."""
        left = self.previous.get(change.key, {})
        return [pair for pair in change.targets if pair in left]

    # ----- people and words that are not names -------------------------------------

    def selected_rows(self) -> list[int]:
        fold = self.fold_row()
        return sorted({index.row() for index in self.table.selectedIndexes() if index.row() != fold})

    def show_tools(self) -> None:
        rows = self.selected_rows()
        self.same_action.setEnabled(len(rows) > 1)
        self.apart_action.setEnabled(bool(rows))
        self.reject_action.setEnabled(bool(rows))

    def on_context_menu(self, position: QPoint) -> None:
        self.show_tools()
        self.more.exec(self.table.viewport().mapToGlobal(position))

    def person_of(self, row: int) -> int:
        return self.table.item(row, JA).data(PERSON_ROLE)

    def set_person(self, row: int, person: int) -> None:
        self.filling, filling = True, self.filling
        self.table.item(row, JA).setData(PERSON_ROLE, person)
        self.filling = filling

    def on_same(self) -> None:
        rows = self.selected_rows()
        if len(rows) > 1:
            # Everyone already grouped with a selected row comes along.
            joined = {self.person_of(row) for row in rows}
            for row in self.name_rows():
                if self.person_of(row) in joined:
                    self.set_person(row, min(joined))
            self.refresh_status()

    def on_apart(self) -> None:
        for row in self.selected_rows():
            self.set_person(row, self.next_person)
            self.next_person += 1
        self.refresh_status()

    def set_rejected(self, row: int, rejected: bool) -> None:
        self.filling, filling = True, self.filling
        ja = self.table.item(row, JA)
        ja.setData(REJECTED_ROLE, rejected)
        font = ja.font()
        font.setStrikeOut(rejected)
        ja.setFont(font)
        if rejected:
            ja.setCheckState(Qt.CheckState.Unchecked)
        self.filling = filling

    def on_reject(self) -> None:
        rows = self.selected_rows()
        # One click takes the selection one way: to rejected unless all of it already is.
        rejected = not all(self.table.item(row, JA).data(REJECTED_ROLE) for row in rows)
        for row in rows:
            self.set_rejected(row, rejected)
        self.refresh_status()

    def on_add(self) -> None:
        self.show_page(NAMES)
        self.filling = True
        row = self.add_row(None)
        self.filling = False
        self.refresh_status()
        self.table.setCurrentCell(row, JA)
        self.table.editItem(self.table.item(row, JA))

    # ----- going on ----------------------------------------------------------------

    def refuse(self, message: str, row: Optional[int] = None) -> None:
        if row is not None:
            self.show_page(NAMES)
            self.table.setRowHidden(row, False)
            self.table.setCurrentCell(row, ZH)
        QMessageBox.warning(self, '人名表', message)

    def choose_legacy_removals(self, text: str, rejected: set[str]) -> str:
        """Offer exact old-format lines only. A default No keeps uncertain handwritten terms."""
        if not rejected:
            return text
        known = {name.ja: name.known for row in self.name_rows()
                 if (name := self.table.item(row, JA).data(NAME_ROLE)) is not None
                 and name.ja in rejected and name.known is not None}
        if not known:
            return text

        def unsigned_lines(lines: list[str]) -> dict[int, str]:
            return {i: line for i, line in enumerate(lines)
                    if i == 0 or not is_auto_name_marker(lines[i - 1])}

        initial = set(unsigned_lines(self.glossary_before.splitlines()).values()) - self.glossary_protected
        lines = text.splitlines()
        possible = {i: line for i, line in unsigned_lines(lines).items()
                    if line in initial and line.partition("->")[0] in known}
        if not possible:
            return text
        # An alias can be missing from the current chapter's table. Use the actual
        # history for the old canonical note, never a guess based on editable cells.
        try:
            memory = load_memory()
        except (OSError, ValueError):
            return text
        targets = {}
        translations = memory.translations()
        for i, line in possible.items():
            ja = line.partition("->")[0]
            if translations.get(ja) != known[ja]:
                continue
            aliases = "、".join(memory.companions(ja))
            note = "人名" if not aliases else f"人名，和 {aliases} 是同一个人"
            if line == f"{ja}->{known[ja]} #{note}":
                targets[i] = line
        if not targets:
            return text
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(self, '是否同时删除旧版术语',
                                      '下面是本章术语表里的原文。它们和旧版生成的格式完全相同，也可能是手写的。'
                                      '是否随这次保存一起删除？选择「否」会保留。\n\n' + '\n'.join(targets.values()),
                                      buttons.Yes | buttons.No, buttons.No)
        if answer != buttons.Yes:
            return text
        return ''.join(line for i, line in enumerate(text.splitlines(keepends=True)) if i not in targets)

    def collect(self) -> Optional[Decision]:
        """Step one's choices, or None after saying what has to be fixed first."""
        confirmed, people, rejected, seen = {}, {}, set(), set()
        for row in self.name_rows():
            item = self.table.item(row, JA)
            ja, zh = item.text().strip(), self.translation(row)
            if item.data(REJECTED_ROLE):
                if ja:
                    rejected.add(ja)
                continue
            if item.checkState() != Qt.CheckState.Checked:
                continue
            if not ja or not zh:
                self.refuse('勾了「记住」的这一行还没填' + ('日文' if not ja else '中文译名') + '。不想记就把勾去掉。', row)
                return None
            if any(mark in ja or mark in zh for mark in FORBIDDEN):
                self.refuse(f'「{ja}」这一行里有「->」「#」或制表符，术语表会认错，请去掉。', row)
                return None
            if ja in seen:
                self.refuse(f'「{ja}」填了两行，请留一行。', row)
                return None
            seen.add(ja)
            confirmed[ja], people[ja] = zh, self.person_of(row)
        current = self.glossary.toPlainText()
        if current != self.glossary_before:
            try:
                parse_text_glossary(current, CHAPTER_GLOSSARY)
            except GlossaryError as error:
                self.show_terms()
                QMessageBox.warning(self, '请检查术语表', str(error))
                return None
        rejected -= confirmed.keys()
        revised = self.choose_legacy_removals(current, rejected)
        glossary = self.edited_glossary(revised)
        return Decision(confirmed, people, rejected, glossary,
                        original_glossary=self.glossary_source if glossary is not None else None)

    def edited_glossary(self, revised: str) -> Optional[str]:
        if revised == self.glossary_before:
            return None
        body, _ = managed_glossary_view(revised)
        if body and not body.endswith('\n'):
            body += '\n'
        return with_managed_glossary_records(body, self.glossary_originals)

    def save_names(self) -> None:
        """An independent decision never carries over picks from a previous visit to step two."""
        decision = self.collect()
        if decision is None:
            return
        if decision.confirmed or decision.rejected or decision.glossary is not None:
            self.finish(decision)
        else:
            super().reject()

    def go_on(self) -> None:
        """Show translated boxes, even on first confirmation with the suggested spelling."""
        decision = self.collect()
        if decision is None:
            return
        if decision != self.pending:
            # A sentence translated again with other names is not what these names would give.
            self.rewritten.clear()
            self.failed.clear()
        rows = build_preview(self.lines, self.names, decision.confirmed, previous=self.previous,
                             include_matches=self.review_all or bool(self.rewritten))
        if not self.review_all:
            # Never hide or lose a retranslation when narrowing the list after going back.
            rows = [row for row in rows if not row.reference or row.key in self.rewritten]
        if not rows and not (self.undecided - decision.confirmed.keys() - decision.rejected):
            self.refresh_status()
            return
        self.pending = decision
        self.pending_terms = self.glossary.toPlainText()
        self.fill_sentences(rows)
        self.show_page(SENTENCES)

    def finish(self, decision: Decision) -> None:
        decision.shown = list(self.shown.values()) if decision is self.pending else []
        decision.approved = frozenset(self.ticked_keys()) if decision.shown else frozenset()
        # “暂不改，稍后核对” defers the review. Saving just the names on step one does too.
        deferred = not decision.approved and not decision.accepted and any(not row.reference for row in decision.shown)
        if decision is self.pending and not deferred:
            decision.reviewed = frozenset(self.undecided - decision.confirmed.keys() - decision.rejected)
        decision.rewritten = {key: text for key, text in self.rewritten.items() if key in decision.approved}
        self.decision = decision
        super().accept()

    def keep_originals(self) -> None:
        """Only rows actually displayed and left unticked can be acknowledged."""
        if self.running is not None or self.pending is None:
            return
        ticked = set(self.ticked_keys())
        self.pending.accepted = frozenset(key for key, row in self.shown.items()
                                          if key not in ticked and not row.reference)
        self.finish(self.pending)

    def save(self) -> None:
        """Step two's main button."""
        if self.running is None and self.pending is not None:
            self.finish(self.pending)

    # ----- step two: the sentences -------------------------------------------------

    def place(self, change: RenamePreview) -> str:
        """The page as the chapter's page list numbers it."""
        stem = PurePath(change.page).stem
        number = self.numbers.get(change.page) or (int(stem) if stem.isdigit() else None)
        return f'第 {number} 页' if number else stem

    def spelling(self, ja: str) -> str:
        name = self.by_ja.get(ja)
        return '' if name is None else name.before or name.known or ''

    def fill_sentences(self, rows: list[RenamePreview]) -> None:
        table = self.sentences
        self.empty_review.setVisible(not rows)
        for widget in (self.sentence_hint, table, self.rerun_all_button):
            widget.setVisible(bool(rows))
        self.batch_status.clear()
        self.syncing = True
        table.setRowCount(0)
        self.shown = {change.key: change for change in rows}
        self.rerun_buttons = {}
        groups: dict[tuple[tuple[str, str], ...], list[RenamePreview]] = {}
        for change in rows:
            groups.setdefault(change.targets, []).append(change)
        for targets, changes in groups.items():
            row = table.rowCount()
            table.insertRow(row)
            labels = []
            for ja, zh in targets:
                old = self.spelling(ja)
                if old and old != zh:
                    labels.append(f'{ja}：{old} → {zh}')
                else:
                    labels.append(ja if ja == zh else f'{ja} → {zh}')
            names = '、'.join(labels)
            heading = QTableWidgetItem(f'{names} · {len(changes)} 句')
            heading.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            table.setItem(row, PICK, heading)
            table.setSpan(row, 0, 1, len(SENTENCE_HEADERS))
            for change in changes:
                self.add_sentence(change)
        self.sync_groups()
        # As on the names: the current cell is a sentence's tick, not a heading spread over its row.
        if rows:
            table.setCurrentCell(1, PICK, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.syncing = False
        self.show_running()

    def add_sentence(self, change: RenamePreview) -> None:
        table = self.sentences
        row = table.rowCount()
        table.insertRow(row)
        pick = QTableWidgetItem()
        pick.setData(KEY_ROLE, change.key)
        source = QTableWidgetItem(change.source)
        source.setToolTip(change.source)
        source.setForeground(QBrush(QColor(self.colours['muted'])))
        for column, item in ((PICK, pick), (SOURCE, source), (CHANGE, QTableWidgetItem())):
            table.setItem(row, column, item)
        holder = QWidget(table)
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(4, 4, 4, 4)
        button = self.button('重翻', 'NamesRerun', holder)
        button.setToolTip('带着上一步定好的人名，把这一句重新翻译一遍；结果出来后勾上就会用它')
        button.setProperty('page', change.page)
        button.setProperty('box', change.box)
        button.clicked.connect(self.on_rerun_clicked)
        layout.addWidget(button)
        layout.addStretch()
        table.setCellWidget(row, RERUN, holder)
        self.rerun_buttons[change.key] = button
        self.show_sentence(row, change)

    def key_of(self, row: int) -> Optional[tuple[str, int]]:
        """The (page, box) of a sentence's row, None for a row heading a change of names."""
        key = self.sentences.item(row, PICK).data(KEY_ROLE)
        return None if key is None else (str(key[0]), int(key[1]))

    def show_sentence(self, row: int, change: RenamePreview) -> None:
        """Fill a sentence's row from what is known about it now: suggestion, retranslation or what to look at."""
        key = change.key
        new = self.rewritten.get(key)
        tickable = new is not None or change.can_apply
        lines = [change.before]
        if new is not None:
            lines.append(f'→ {new}（重翻）')
        elif change.reference:
            lines.append('已确认保留原译' if self.kept_before(change) else '仅供核对')
        elif change.can_apply:
            lines.append(f'→ {change.after}')
            if change.doubt:
                lines.append('要你看：' + change.doubt)
        else:
            lines.append('要你看：' + plain_reason(change, {ja: self.spelling(ja) for ja, _ in change.targets}))
        if key == self.running:
            lines.append('正在重翻…')
        elif key in self.failed:
            lines.append('重翻没成功：' + self.failed[key])
        table = self.sentences
        pick, text = table.item(row, PICK), table.item(row, CHANGE)
        text.setText('\n'.join(lines))
        text.setToolTip(text.text())
        text.setForeground(QBrush(QColor(self.colours['strong' if tickable or change.reference else 'review'])))
        kept = self.kept_before(change)
        if change.reference:
            note = ''
        elif len(kept) == len(change.targets):
            note = ' · 上次没改'
        elif kept:
            note = ' · 上次没改' + '、'.join(f'「{ja}」' for ja, _ in kept)
        else:
            note = ''
        pick.setText(self.place(change) + note)
        fixed = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if tickable:
            pick.setFlags(fixed | Qt.ItemFlag.ItemIsUserCheckable)
            # Ticked unless an earlier save left one of its names as it was, or its old name may be an
            # ordinary word there; a tick set by hand stays with its sentence.
            stored = self.picks.get(key)
            ticked = (stored[1] if stored is not None and stored[0] == change
                      else new is not None or not kept and not change.doubt)
            pick.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        else:
            pick.setFlags(fixed)
            pick.setData(Qt.ItemDataRole.CheckStateRole, None)

    def heading_rows(self) -> list[int]:
        return [row for row in range(self.sentences.rowCount()) if self.key_of(row) is None]

    def members(self, heading: int) -> list[int]:
        """The sentence rows under a heading row."""
        rows = []
        for row in range(heading + 1, self.sentences.rowCount()):
            if self.key_of(row) is None:
                break
            rows.append(row)
        return rows

    def tickable(self, row: int) -> bool:
        return bool(self.sentences.item(row, PICK).flags() & Qt.ItemFlag.ItemIsUserCheckable)

    def sync_groups(self) -> None:
        """Give each heading the tick of its sentences: all, none or some; no box when none can be ticked."""
        table = self.sentences
        for heading in self.heading_rows():
            states = {table.item(row, PICK).checkState() for row in self.members(heading) if self.tickable(row)}
            item = table.item(heading, PICK)
            if not states:
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setData(Qt.ItemDataRole.CheckStateRole, None)
                continue
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(states.pop() if len(states) == 1 else Qt.CheckState.PartiallyChecked)

    def on_pick_changed(self, item: QTableWidgetItem) -> None:
        if self.syncing or item.column() != PICK:
            return
        self.syncing = True
        key = self.key_of(item.row())
        rows = [item.row()] if key is not None else [row for row in self.members(item.row()) if self.tickable(row)]
        # A heading set to some sentences becomes all of them when clicked.
        state = Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Unchecked else Qt.CheckState.Checked
        for row in rows:
            pick = self.sentences.item(row, PICK)
            pick.setCheckState(state)
            change = self.shown[self.key_of(row)]
            self.picks[change.key] = change, state == Qt.CheckState.Checked
        self.sync_groups()
        self.syncing = False
        self.show_running()

    def ticked_keys(self) -> list[tuple[str, int]]:
        return [self.key_of(row) for row in range(self.sentences.rowCount())
                if self.key_of(row) is not None and self.tickable(row)
                and self.sentences.item(row, PICK).checkState() == Qt.CheckState.Checked]

    def fit_sentences(self) -> None:
        if self.stack.currentIndex() == SENTENCES:
            self.sentences.resizeRowsToContents()

    def show_running(self) -> None:
        """Enable what may be pressed while a sentence is or is not being translated again; count the ticks."""
        idle = self.running is None
        for button in self.rerun_buttons.values():
            button.setEnabled(idle)
        self.back_button.setEnabled(idle)
        self.save_button.setEnabled(idle)
        self.rerun_all_button.setEnabled(idle or bool(self.batch))
        self.rerun_all_button.setText('本句后停止' if self.batch is not None else f'全部重翻（{len(self.shown)} 句）')
        ticked = set(self.ticked_keys())
        count = len(ticked)
        left = sum(key not in ticked and not row.reference for key, row in self.shown.items())
        self.keep_button.setVisible(bool(left))
        self.keep_button.setEnabled(idle and bool(left))
        self.keep_button.setText(f'改 {count} 句，保留 {left} 句' if count else '确认无误，保留原译')
        self.keep_button.setToolTip(f'保存勾选的修改，并确认保留其余 {left} 句原译，不再提醒')
        self.save_button.setText(f'保存，改 {count} 句' if count else '暂不改，稍后核对' if left else '保存，不改句子')

    def on_rerun_clicked(self) -> None:
        button = self.sender()
        key = (str(button.property('page')), int(button.property('box')))
        if self.running is not None or key not in self.shown:
            return
        self.batch_status.clear()
        self.start_rerun(key)

    def on_rerun_all(self) -> None:
        if self.batch is not None:
            self.batch.clear()
            self.rerun_all_button.setEnabled(False)
            self.batch_status.setText('等当前句翻完后停止…')
            return
        if self.running is not None or not self.rerun_buttons:
            return
        # Button order follows the visible groups, including sentences that need a new
        # translation before they can be ticked. A box with several names appears once.
        self.batch = deque(self.rerun_buttons)
        self.batch_done = self.batch_failed = 0
        self.start_rerun(self.batch.popleft())

    def start_rerun(self, key: tuple[str, int]) -> None:
        self.running = key
        self.failed.pop(key, None)
        self.refresh_sentence(key)
        if self.batch is not None:
            self.batch_status.setText(f'正在重翻 {self.batch_done + 1}/{len(self.shown)}')
        self.show_running()
        self.retranslate_requested.emit(*key)

    def show_retranslation(self, page: str, box: int, text: Optional[str], error: str = '', *,
                           blocked: bool = False) -> None:
        """Show what translating a sentence again gave: its new translation, or ``error`` when there is none."""
        key = (page, box)
        if self.running != key:
            return
        self.running = None
        change = self.shown[key]
        if text is not None and rewrite_rich(change.rich_before, change.before, text) is None:
            # The box cannot take it; what the sentence offered before stays as it was.
            text, error = None, '分行或格式和这个框对不上，没有用上：' + text.replace('\n', ' / ')
        if text is not None:
            if self.batch is None:
                # An explicit single retry selects its result. A batch respects earlier opt-outs.
                self.picks.pop(key, None)
            elif key not in self.rewritten:
                # Rewriting the whole box could also replace a second person's
                # accepted original, which isn't itself a replacement target.
                protected = self.kept_before(change) or any(
                    entry.get('accepted') is True and self.pending.confirmed.get(ja, zh) == zh
                    for (ja, zh), entry in self.previous.get(key, {}).items())
                stored = self.picks.get(key)
                if protected and (stored is None or stored[0] != change):
                    self.picks[key] = change, False
            self.rewritten[key] = text
        else:
            self.failed[key] = error
        self.refresh_sentence(key)
        if self.batch is not None:
            self.batch_done += 1
            if text is None:
                self.batch_failed += 1
            # A GPU refusal can arrive synchronously from emit(). It applies to the whole batch.
            if self.batch and not blocked:
                self.start_rerun(self.batch.popleft())
                return
            self.batch = None
            summary = '已停止，' if blocked or self.batch_done < len(self.shown) else ''
            summary += f'成功 {self.batch_done - self.batch_failed} 句'
            if self.batch_failed:
                summary += f'，失败 {self.batch_failed} 句'
            self.batch_status.setText(summary)
        self.show_running()

    def refresh_sentence(self, key: tuple[str, int]) -> None:
        row = next((row for row in range(self.sentences.rowCount()) if self.key_of(row) == key), None)
        if row is None:
            return
        self.syncing = True
        self.show_sentence(row, self.shown[key])
        self.sync_groups()
        self.syncing = False
        if self.stack.currentIndex() == SENTENCES:
            self.sentences.resizeRowToContents(row)


class BusyNote(QDialog):
    """A note that stays in front while a step runs; it closes only when the step ends."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint)
        self.setWindowTitle('人名表')
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(360)
        self.label = QLabel(text, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.addWidget(self.label)

    def show_text(self, text: str) -> None:
        self.label.setText(text)

    def reject(self) -> None:
        # Escape and the close button: the step is still running and its pages are half written.
        pass

    def finish(self) -> None:
        super().reject()
