"""Stage selected text, repair pixels and page context without editing the open page."""
from copy import copy, deepcopy
from dataclasses import dataclass

from ballontranslator.utils.config import RunStatus
from ballontranslator.utils.io_utils import text_is_empty


@dataclass
class TranslationState:
    """Only state owned by translation, never another stage's progress bits.

    >>> TranslationState.keys[0]
    'translation_target'
    """

    keys = ('translation_target', 'translation_failure', 'llm_visual_summary')
    complete: int
    fields: dict
    memory: object
    window: object = None
    pending: object = None

    @classmethod
    def read(cls, project, key, translator=None):
        info = project._image_info.get(key, {})
        return cls(info.get('finish_code', 0) & RunStatus.FIN_TRANSLATE,
                   {k: deepcopy(info[k]) for k in cls.keys if k in info},
                   deepcopy(project._llm_compact_memory),
                   getattr(translator, '_history_window', None),
                   deepcopy(getattr(translator, '_pending_visual_summaries', {}).get(str(key))))

    def apply(self, project, key, translator, previous):
        info = project._image_info[key]
        info['finish_code'] = (info['finish_code'] & ~RunStatus.FIN_TRANSLATE) | self.complete
        for name in self.keys:
            if name == 'llm_visual_summary' and info.get(name) != previous.fields.get(name):
                continue
            if name in self.fields:
                info[name] = deepcopy(self.fields[name])
            else:
                info.pop(name, None)
        # Do not roll back an independent change to chapter memory or another run's cache.
        if self.memory != previous.memory and project._llm_compact_memory == previous.memory:
            project._llm_compact_memory = deepcopy(self.memory)
        if translator is not None:
            if translator._history_window is previous.window:
                translator._history_window = self.window
            pending = translator._pending_visual_summaries
            if pending.get(str(key)) == previous.pending:
                if self.pending is None:
                    pending.pop(str(key), None)
                else:
                    pending[str(key)] = deepcopy(self.pending)


@dataclass
class TranslationChange:
    """Keep only small, reversible page metadata in the canvas undo stack."""

    key: str
    translator: object
    before: TranslationState
    after: TranslationState

    def apply(self, project, redo):
        target, prior = (self.after, self.before) if redo else (self.before, self.after)
        target.apply(project, self.key, self.translator, prior)


class SelectionRun:
    """One selected operation. Only the GUI thread sees scene objects.

    >>> from ballontranslator.utils.proj_imgtrans import ProjImgTrans
    >>> from ballontranslator.utils.textblock import TextBlock
    >>> project = ProjImgTrans()
    >>> project.current_img = 'page'
    >>> project.pages['page'] = [TextBlock(text=['old'])]
    >>> run = SelectionRun(project, 0, [0])
    >>> run.blocks[0].text = ['new']
    >>> project.pages['page'][0].get_text()
    'old'
    """

    def __init__(self, project, mode, indices, page=None):
        self.mode = mode
        self.indices = list(indices)
        self.page_key = key = project.current_img
        self.skipped = []
        self.drawn = {}
        self.hand_regions = {}
        self.covered_originals = {}  # hand index -> retained source blocks covered by it
        self.replacements = {}  # new index -> original artwork index, until UI commit
        self.styled_drawn: dict[int, tuple[float | None, set[str]]] = {}
        self.layout_sources = {}
        self.drawn_masks = {}
        self.redraw_sources = {}  # hand index -> original detection and nearby lettering
        self.redraw_peers: dict[int, list[int]] = {}
        self.check_ink: set[int] = set()
        self.blank = set()
        self.detect_settings = None
        self.successful = False
        self.stop_event = None
        self.history = None
        self.translator = None
        self.project = work = copy(project)
        work.pages = project.pages.copy()
        # Keep the order and object identity used by the translator for grouping,
        # history and reporting the actual page box number on failure.
        work.pages[key] = deepcopy(project.pages[key] if page is None else page)
        self.page = work.pages[key]
        self.blocks = [self.page[i] for i in self.indices]
        for block in self.blocks:
            block.region_inpaint_dict = None
        if mode in (-1, 1, 2):
            work._image_info = {k: v.copy() for k, v in project._image_info.items()}
            work._llm_compact_memory = deepcopy(project._llm_compact_memory)
        if mode > 1:
            # Kept artwork has no erasure mask. Use the existing cancellable
            # detection path to obtain fresh ink for explicit repair.
            for i in self.indices:
                if self.page[i].keep_original:
                    self.drawn[i] = tuple(self.page[i].xyxy)
            work.mask_array = project.mask_array.copy()
            work.inpainted_array = project.inpainted_array.copy()

    @staticmethod
    def _stamp(window):
        manager, canvas = window.st_manager, window.canvas
        return (window.module_manager._helper_page_revision,
                canvas.text_undo_stack.index(), canvas.draw_undo_stack.index(),
                tuple((id(item), id(item.blk), item.document().revision(),
                       pair.e_source.document().revision(), pair.e_trans.document().revision(),
                       tuple(item.absBoundingRect()), item.rotation())
                      for item, pair in zip(manager.textblk_item_list, manager.pairwidget_list)))

    @staticmethod
    def drawn_state(item) -> tuple[str, dict, dict]:
        # A font or colour edit can live only in the empty paragraph
        # until the formatting panel releases the item.
        return (item.toHtml(), deepcopy(item.fontformat.to_serializable_dict()),
                item.get_fontformat().to_serializable_dict())

    @classmethod
    def capture(cls, window, items, mode):
        manager = window.st_manager
        page = []
        for item, pair in zip(manager.textblk_item_list, manager.pairwidget_list):
            block = copy(item.blk)
            source = pair.e_source.toPlainText()
            if source != block.get_text():
                block.text = source
            block.translation = item.toPlainText()
            page.append(block)
        run = cls(window.imgtrans_proj, mode, [item.idx for item in items], page)
        run.stamp = cls._stamp(window)
        run.targets = {item.idx: item for item in items}
        if mode in (-1, 0, 1, 2):
            for item in items:
                created = getattr(item, '_new_drawn_state', None)
                if created is None or item.rotation() or item.toPlainText():
                    continue
                block = run.page[item.idx]
                if block.bubble_shape is not None or block.text_alpha_mask is not None:
                    continue
                # The displayed frame may have moved since xyxy was committed.
                # Even a styled blank must read and check the current pixels.
                block._bounding_rect = item.absBoundingRect()
                block.sync_xyxy_from_bounding_rect()
                run.hand_regions[item.idx] = tuple(block.xyxy)
                current = cls.drawn_state(item)
                if created[:2] == current[:2]:
                    run.drawn[item.idx] = run.hand_regions[item.idx]
                elif mode != 0:
                    # Styling a blank box must not disable fitting. Only explicit
                    # placement choices take precedence over the page defaults.
                    changes = {key for before, now in zip(created[1:], current[1:])
                               for key in before if before[key] != now[key]}
                    size = current[2]['font_size'] if 'font_size' in changes else None
                    run.styled_drawn[item.idx] = size, changes
        if mode == 2 and run.hand_regions:
            from ballontranslator.modules.textdetector.hand_drawn import covered_blocks
            originals = [b for b in run.page if b.keep_original]
            for i, rect in run.hand_regions.items():
                # Measure coverage of the lettering, not the amount of padding.
                covered = list(covered_blocks(rect, originals))
                if covered:
                    run.covered_originals[i] = covered
                elif i not in run.drawn:
                    # A styled selection normally bypasses detection. Only borrow
                    # source evidence when an old box can actually obscure it.
                    from .selected_overlap import blockers
                    if blockers(run, i, rect, run.page[i]):
                        run.check_ink.add(i)
        return run

    @property
    def detection_regions(self):
        # Even a manually styled redraw needs fresh ink. It keeps its own layout policy.
        return self.drawn | {i: self.hand_regions[i] for i in self.hand_regions
                             if i in self.covered_originals or i in self.check_ink}

    def check_blank(self):
        """No model preparation for an entirely empty set of hand selections."""
        if self.hand_regions and self.mode != -1 and self.project.img_array is not None:
            from ballontranslator.modules.textdetector.hand_drawn import is_blank
            self.blank = {i for i, rect in self.hand_regions.items()
                          if is_blank(self.project.img_array, rect)}
        return len(self.blank) == len(self.indices)

    def prepare_drawn(self, candidates, mask, detector=None, *, grouped=False):
        from .selected_detection import prepare
        prepare(self, candidates, mask, detector, grouped=grouped)

    def finish_drawn_ocr(self):
        # OCR runs with split_textblk=True: the page list and work blocks
        # share one object per target even for a joined passage.
        for i in self.blank:
            self.page[i].text = []

    def is_current(self, window):
        live = window.imgtrans_proj
        items = window.st_manager.textblk_item_list
        return (live.load_identity is self.project.load_identity and live.current_img == self.page_key
                and live.img_array is self.project.img_array
                and self.stamp == self._stamp(window)
                and all(i < len(items) and items[i] is item for i, item in self.targets.items())
                and (self.history is None or
                     self.history.before == TranslationState.read(live, self.page_key, self.history.translator)))

    def skip_empty(self, previous):
        """Keep empty OCR results out of translation, repair and completion checks."""
        kept = []
        for i, old in zip(self.indices, previous):
            if text_is_empty(self.page[i].get_text()):
                self.skipped.append(i)
                self.page[i] = old
            else:
                kept.append(i)
        self.indices = kept
        self.blocks = [self.page[i] for i in kept]

    def prepare_translation(self, translator):
        # Qwen can update its history window and pending summary during inference.
        # Its copy must own a separate dictionary, including during unload.
        self.translator = translator
        self.owner = None
        if hasattr(translator, '_pending_visual_summaries'):
            self.owner = translator
            self.translator = copy(translator)
            self.translator._pending_visual_summaries = deepcopy(translator._pending_visual_summaries)
        self.before = TranslationState.read(self.project, self.page_key, self.owner)

    def finish_translation(self, mark_finished):
        if all(b.keep_original or text_is_empty(b.get_text()) or str(b.translation or '').strip() for b in self.page):
            mark_finished(self.project, self.page_key, self.translator)
            after = TranslationState.read(self.project, self.page_key, self.translator if self.owner is not None else None)
            self.history = TranslationChange(self.page_key, self.owner, self.before, after)
