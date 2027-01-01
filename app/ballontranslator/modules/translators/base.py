from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Union
import functools
import statistics
import unicodedata

from .exceptions import InvalidSourceOrTargetLanguage, TranslatorSetupFailure, MissingTranslatorParams, TranslatorNotValid
from ballontranslator.utils.textblock import TextBlock, dialogue_groups
from ..base import BaseModule
from ..exceptions import PageTranslationError
from ballontranslator.utils.registry import Registry
from ballontranslator.utils.io_utils import text_is_empty
from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.config import OCRTextPostprocess, TranslateContext, pcfg
from ballontranslator.utils.text_processing import (
    finalize_translation_text,
    manga_punctuation,
    substitute_keywords,
)

if TYPE_CHECKING:
    from ballontranslator.utils.proj_imgtrans import ProjImgTrans


TRANSLATORS = Registry('translators')
register_translator = TRANSLATORS.register_module

LANGMAP_GLOBAL = {
    'Auto': '',
    '简体中文': '',
    '繁體中文': '',
    '日本語': '',
    'English': '',
    '한국어': '',
    'Tiếng Việt': '',
    'čeština': '',
    'Nederlands': '',
    'Français': '',
    'Deutsch': '',
    'magyar nyelv': '',
    'Italiano': '',
    'Polski': '',
    'Português': '',
    'Brazilian Portuguese': '',
    'limba română': '',
    'русский язык': '',
    'Español': '',
    'Türk dili': '',
    'украї́нська мо́ва': '',  
    'Thai': '',
    'Arabic': '',
    'Hindi': '',
    'Malayalam': '',
    'Tamil': '',
}

SYSTEM_LANG = ''
SYSTEM_LANGMAP = {
    'zh-CN': '简体中文'        
}

_CHS2CHT_CONVERTER = None


def translate_page_blocks(translator: 'BaseTranslator', blocks: List[TextBlock], *,
                          project: 'ProjImgTrans', page_key: str) -> None:
    """Keep artwork out of requests, including model-specific empty-page prompts.

    Translate the actual page objects so history, joined bubbles and saved
    translations keep their identities. Failures still name the editor's box.
    """
    active = [i for i, block in enumerate(blocks) if not getattr(block, 'keep_original', False)]
    if blocks and not active:
        return
    request = blocks if len(active) == len(blocks) else [blocks[i] for i in active]
    try:
        translator.translate_textblk_lst(request, project=project, page_key=page_key, full_page=True)
    except PageTranslationError as exc:
        if request is not blocks and 0 < exc.box <= len(active):
            raise PageTranslationError(exc.reason, active[exc.box - 1] + 1) from None
        raise


def punctuation_only(text: str) -> bool:
    """Match punctuation without treating kana, including small tsu, as noise.

    >>> punctuation_only('．．．！'), punctuation_only('．．．ッ')
    (True, False)
    """
    # The existing ellipsis normalizer also accepts ⋯, a mathematical symbol.
    return bool(text.strip()) and all(
        c.isspace() or c == '⋯' or unicodedata.category(c).startswith('P') for c in text
    )


def preprocess_translation_text(
    text: str,
    substitutions: Sequence[Mapping],
) -> str:
    """Apply source substitutions before sending text to a translator.

    >>> rules = [{'keyword': 'Hero', 'sub': 'Champion', 'use_reg': False,
    ...           'case_sens': True}]
    >>> preprocess_translation_text('Hero returns', rules)
    'Champion returns'
    """

    return substitute_keywords(text, substitutions)


def postprocess_translation_text(
    text: str,
    source_language: str,
    target_language: str,
    substitutions: Sequence[Mapping],
    *,
    source_text: str = '',
    tidy_manga_punctuation: bool = True,
    comma_to_space: bool = False,
    letter_case: str = OCRTextPostprocess.NONE,
    convert_to_traditional: bool = False,
    full_page: bool = False,
) -> str:
    """Apply the fixed translation finalization order for one result.

    Full-page processing applies normalization, substitution, then letter case.
    Selected-block translation applies substitutions. Both paths tidy punctuation
    for new Japanese-to-Simplified-Chinese translations after the user's rules.

    >>> rules = [{'keyword': 'A', 'sub': 'X', 'use_reg': False,
    ...           'case_sens': True}]
    >>> postprocess_translation_text(
    ...     'Ａ', 'English', 'English', rules, full_page=True)
    'X'
    >>> postprocess_translation_text(
    ...     'Ａ', 'English', 'English', rules, full_page=False)
    'Ａ'
    """

    if convert_to_traditional and target_language == '繁體中文':
        global _CHS2CHT_CONVERTER
        if _CHS2CHT_CONVERTER is None:
            import opencc

            _CHS2CHT_CONVERTER = opencc.OpenCC('s2t')
        text = _CHS2CHT_CONVERTER.convert(text)

    if full_page:
        text = finalize_translation_text(
            text,
            source_language,
            target_language,
            substitute=lambda value: substitute_keywords(value, substitutions),
            letter_case=letter_case,
        )
    else:
        text = substitute_keywords(text, substitutions)
    if source_language == '日本語' and target_language == '简体中文' and source_text.strip():
        text = manga_punctuation(
            text, source_text, tidy=tidy_manga_punctuation, comma_to_space=comma_to_space,
        )
    return text


def text_weight(text: str) -> float:
    """Approximate meaning-bearing length across scripts.

    An ideograph or Hangul syllable counts 1, kana 0.5 (they carry grammar and
    inflection), and other letters and digits 0.35, roughly one Japanese
    character per three Latin letters. Punctuation and symbols count nothing.

    >>> text_weight('一体どう'), text_weight('，……')
    (3.0, 0.0)
    """
    weight = 0.
    for char in text:
        if unicodedata.category(char)[0] not in 'LN':
            continue
        name = unicodedata.name(char, '')
        weight += 1. if name.startswith(('CJK', 'HANGUL')) else .5 if name.startswith(('HIRAGANA', 'KATAKANA')) else .35
    return weight


def misaligned_translations(sources: Sequence[str], translations: Sequence[str],
                            names: Optional[Sequence[str]] = None) -> Dict[int, str]:
    """Flag page translations whose length suggests content moved between items.

    A page's items keep a fairly steady translated-to-source length ratio, so the
    page median is the baseline. An item flags when it is empty, far shorter or
    longer than its source, or when it gained length while an item at most two
    away lost it: the signature of one line's meaning landing in another's box.
    Items are dialogue units, so joined bubbles are measured as one. ``names``
    labels items in the reasons (default: their 1-based position).

    >>> misaligned_translations(['これは一体どういうことかな', 'まるで私が', 'イカされた',
    ...                          '少し乳首に', '媚薬を使って調教をした後みたいなおっぱいじゃないか'],
    ...                         ['这到底是怎么回事', '就像我', '被下药调教了一样', '只要稍微碰', '就不是那种胸部吗'])
    {2: '译文可能混入了第 5 句的内容', 4: '内容可能被挪到了第 3 句'}
    """
    names = names or [f'第 {index + 1} 句' for index in range(len(sources))]
    source_weights = [text_weight(text) for text in sources]
    translation_weights = [text_weight(text) for text in translations]
    ratios = [translated / source for source, translated in zip(source_weights, translation_weights)
              if source >= 3 and translated > 0]
    median = statistics.median(ratios) if len(ratios) >= 3 else 1.
    flags = {}
    for index, (source, translated) in enumerate(zip(source_weights, translation_weights)):
        if source < 2 or translated < 5 or translated <= 1.8 * median * source:
            continue
        for other in range(max(0, index - 2), min(len(sources), index + 3)):
            lost = source_weights[other] >= 5 and translation_weights[other] < .6 * median * source_weights[other]
            if other != index and lost:
                flags.setdefault(index, f'译文可能混入了{names[other]}的内容')
                flags.setdefault(other, f'内容可能被挪到了{names[index]}')
    for index, (source, translated) in enumerate(zip(source_weights, translation_weights)):
        if source >= 1 and translated == 0:
            flags.setdefault(index, '译文为空')
        elif source >= 8 and translated < .35 * median * source:
            flags.setdefault(index, '译文比原文短很多，可能漏译或串位')
        elif translated >= 8 and translated > 3 * median * source:
            flags.setdefault(index, '译文比原文长很多，可能串位')
    return dict(sorted(flags.items()))


def check_language_support(check_type: str = 'source'):
    
    def decorator(set_lang_method):
        @functools.wraps(set_lang_method)
        def wrapper(self, lang: str = ''):
            if check_type == 'source':
                supported_lang_list = self.supported_src_list
            else:
                supported_lang_list = self.supported_tgt_list
            if not lang in supported_lang_list:
                msg = '\n'.join(supported_lang_list)
                raise InvalidSourceOrTargetLanguage(f'Invalid {check_type}: {lang}\n', message=msg)
            return set_lang_method(self, lang)
        return wrapper

    return decorator


class BaseTranslator(BaseModule):

    concate_text = True
    cht_require_convert = False
    # Translators that read joined speech bubbles as one passage receive
    # ``groups``: one label per source, shared by joined bubbles.
    joins_dialogue = False
    # A glossary file read in place of the chapter's. The names table sets it on its own
    # instance to retranslate one sentence with names that are not saved yet.
    glossary_override = ''

    def __init__(self,
                 lang_source: str, 
                 lang_target: str,
                 raise_unsupported_lang: bool = True,
                 **params) -> None:
        super().__init__(**params)
        self.name = ''
        for key in TRANSLATORS.module_dict:
            if TRANSLATORS.module_dict[key] == self.__class__:
                self.name = key
                break
        self.textblk_break = '\n##\n'
        self.lang_source: str = lang_source
        self.lang_target: str = lang_target
        self.lang_map: Dict = LANGMAP_GLOBAL.copy()
        
        try:
            self.setup_translator()
        except Exception as e:
            if isinstance(e, MissingTranslatorParams):
                raise e
            else:
                raise TranslatorSetupFailure(e)
            
        # enable traditional chinese by converting from simplified chinese
        if self.cht_require_convert and not self.lang_map['繁體中文']:
            self.lang_map['繁體中文'] = self.lang_map['简体中文']

        self.valid_lang_list = [lang for lang in self.lang_map if self.lang_map[lang] != '']

        try:
            self.set_source(lang_source)
            self.set_target(lang_target)
        except InvalidSourceOrTargetLanguage as e:
            if raise_unsupported_lang:
                raise e
            else:
                lang_source = self.supported_src_list[0]
                lang_target = self.supported_tgt_list[0]
                self.set_source(lang_source)
                self.set_target(lang_target)

    def _setup_translator(self):
        raise NotImplementedError

    def setup_translator(self):
        self._setup_translator()

    @check_language_support(check_type='source')
    def set_source(self, lang: str):
        self.lang_source = lang

    @check_language_support(check_type='target')
    def set_target(self, lang: str):
        self.lang_target = lang

    def _translate(self, src_list: List[str]) -> List[str]:
        raise NotImplementedError

    def translate(
        self,
        text: Union[str, List],
        *,
        project: Optional['ProjImgTrans'] = None,
        page_key: Optional[str] = None,
        commit_history_window: bool = False,
    ) -> Union[str, List]:
        """Translate text while accepting optional page context from the UI boundary.

        Base translators intentionally ignore the context keywords. Third-party
        translators that override this public method should accept the same keywords.

        >>> class Echo(BaseTranslator):
        ...     def _setup_translator(self):
        ...         self.lang_map.update({'日本語': 'ja', 'English': 'en'})
        ...     def _translate(self, text):
        ...         return text
        >>> Echo('日本語', 'English').translate('text', page_key='001.png')
        'text'
        """
        if text_is_empty(text):
            return text
        if not self.all_model_loaded():
            self.load_model()

        is_list = isinstance(text, List)
        concate_text = (
            is_list
            and self.concate_text
            and pcfg.module.translate_context == TranslateContext.Page
        )
        text_source = self.textlist2text(text) if concate_text else text
        
        src_is_list = isinstance(text_source, List)
        if src_is_list: 
            text_trans = self._translate(text_source)
        else:
            text_trans = self._translate([text_source])[0]
        
        if text_trans is None:
            if is_list:
                text_trans = [''] * len(text)
            else:
                text_trans = ''
        elif concate_text:
            text_trans = self.text2textlist(text_trans)
            
        if is_list:
            try:
                assert len(text_trans) == len(text)
            except:
                LOGGER.error('This translator seems to messed up the translation which resulted in inconsistent translated line count.\n \
                             Set concate_text to False or change textblk_break in the source code may solve the problem.')
                raise

        return text_trans

    def textlist2text(self, text_list: List[str]) -> str:
        # some translators automatically strip '\n'
        # so we insert '\n###\n' between concated text instead of '\n' to avoid mismatch
        return self.textblk_break.join(text_list)

    def text2textlist(self, text: str) -> List[str]:
        breaker = self.textblk_break.replace('\n', '') or '\n'
        text_list = text.split(breaker)
        return [text.lstrip().rstrip() for text in text_list]

    def translate_textblk_lst(
        self,
        textblk_lst: List[TextBlock],
        *,
        project: Optional['ProjImgTrans'] = None,
        page_key: Optional[str] = None,
        full_page: bool = False,
    ):
        """Translate non-empty blocks and apply the fixed finalization rules."""
        non_empty_ids, text_list, originals = (
            BaseTranslator._prepare_textblock_sources(self, textblk_lst)
        )
        translations = originals.copy()

        if len(text_list) > 0:
            commit_history_window = full_page
            if (
                not commit_history_window
                and project is not None
                and page_key is not None
            ):
                pages = getattr(project, 'pages', None)
                page = (
                    pages.get(page_key)
                    if isinstance(pages, Mapping)
                    else None
                )
                if page is not None:
                    # A selected request represents a page only when it includes
                    # every block that has source text.
                    selected_blocks = {id(block) for block in textblk_lst}
                    commit_history_window = all(
                        not block.get_text().strip()
                        or getattr(block, 'keep_original', False)
                        or id(block) in selected_blocks
                        for block in page
                    )
            extra = {}
            if self.joins_dialogue:
                extra['groups'] = dialogue_groups([textblk_lst[index] for index in non_empty_ids])
            try:
                _translations = self.translate(
                    text_list,
                    project=project,
                    page_key=page_key,
                    commit_history_window=commit_history_window,
                    **extra,
                )
            except PageTranslationError as exc:
                # Map the request position through omitted blank blocks and selections.
                box = 0
                if 0 < exc.box <= len(non_empty_ids):
                    index = non_empty_ids[exc.box - 1]
                    if full_page:
                        box = index + 1
                    elif project is not None and page_key is not None:
                        blocks = project.pages.get(page_key, ())
                        box = next((i for i, block in enumerate(blocks, 1)
                                    if block is textblk_lst[index]), 0)
                raise PageTranslationError(exc.reason, box) from None
            for ii, idx in enumerate(non_empty_ids):
                translations[idx] = _translations[ii]

        translations = [
            postprocess_translation_text(
                translation,
                self.lang_source,
                self.lang_target,
                pcfg.mt_sublist,
                source_text=source,
                tidy_manga_punctuation=pcfg.tidy_manga_punctuation,
                comma_to_space=pcfg.manga_comma_to_space,
                letter_case=pcfg.let_letter_case,
                convert_to_traditional=self.cht_require_convert,
                full_page=full_page,
            )
            for source, translation in zip(originals, translations)
        ]

        for tr, blk in zip(translations, textblk_lst):
            blk.translation = tr

    def on_page_translation_finished(
        self,
        project: 'ProjImgTrans',
        page_key: str,
    ) -> None:
        """Commit translator-owned context after page finalization."""

    def _prepare_textblock_sources(
        self,
        textblk_lst: List[TextBlock],
    ):
        """Collect non-empty sources after applying configured substitutions.

        >>> from .trans_local_novel import LocalSakura
        >>> translator = LocalSakura('日本語', '简体中文')
        >>> translator._prepare_textblock_sources([TextBlock(text=['text'])])[:2]
        ([0], ['text'])
        """
        non_empty_ids = []
        text_list = []
        originals = []
        for ii, blk in enumerate(textblk_lst):
            text = blk.get_text()
            if text.strip() != '':
                non_empty_ids.append(ii)
                text_list.append(
                    preprocess_translation_text(text, pcfg.pre_mt_sublist)
                )
            originals.append(text)

        return non_empty_ids, text_list, originals

    def supported_languages(self) -> List[str]:
        return self.valid_lang_list

    @property
    def supported_tgt_list(self) -> List[str]:
        return self.valid_lang_list

    @property
    def supported_src_list(self) -> List[str]:
        return self.valid_lang_list
        
    def delay(self) -> float:
        if 'delay' in self.params:
            delay = self.params['delay']
            if delay:
                try:
                    return float(delay)
                except:
                    pass
        return 0.
