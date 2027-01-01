import json, os, re, string, traceback
import os.path as osp
import copy
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping, Optional

from . import shared
from .fontformat import (
    FontFormat,
    normalize_fontformat_effect_payload,
    warn_ignored_legacy_effects,
)
from .structures import List, Dict, Config, field, nested_dataclass
from .logger import logger as LOGGER
from .io_utils import json_dump_nested_obj, np, serialize_np
from .llm_profiles import (
    LLMProfile,
    default_codex_profile,
    default_profiles,
    load_profiles,
    profile_by_id,
    profile_to_dict,
    normalize_codex_models,
    sync_codex_profile,
)
from .portable_models import LOCAL_OLLAMA_URL, PORTABLE_MODULES, QWEN_MODEL, QWEN_PROFILE, is_portable, module_display_name
from .secret_store import SecretStore
from .text_effects import without_project_raster_effects

class RunStatus:
    FIN_DET = 1
    FIN_OCR = 2
    FIN_INPAINT = 4
    FIN_TRANSLATE = 8
    FIN_ALL = 15


class TranslateContext:
    """Canonical translation grouping values stored in module config.

    >>> TranslateContext.Page
    'page'
    """

    TextBlock = 'textblock'
    Page = 'page'
    Valid = (TextBlock, Page)


class LLMTranslateContext:
    """Canonical LLM translation-context modes stored in module config.

    >>> LLMTranslateContext.HISTORY
    'history'
    """

    PAGE = 'page'
    HISTORY = 'history'
    Valid = (PAGE, HISTORY)


class LLMGlossaryMode:
    """Canonical glossary selection modes stored in module config.

    >>> LLMGlossaryMode.Matching
    'matching'
    """

    Matching = 'matching'
    All = 'all'
    Valid = (Matching, All)


class OCRTextPostprocess:
    """Canonical OCR text postprocessing modes stored in module config.

    >>> OCRTextPostprocess.CAPITALIZE
    'capitalize'
    """

    NONE = 'none'
    CAPITALIZE = 'capitalize'
    UPPERCASE = 'uppercase'
    Valid = (NONE, CAPITALIZE, UPPERCASE)


@nested_dataclass
class ModuleConfig(Config):
    textdetector: str = PORTABLE_MODULES['textdetector'][0]
    ocr: str = PORTABLE_MODULES['ocr'][0]
    inpainter: str = PORTABLE_MODULES['inpainter'][0]
    translator: str = PORTABLE_MODULES['translator'][0]
    enable_detect: bool = True
    keep_exist_textlines: bool = False
    filter_mask_by_bboxes: bool = False
    enable_ocr: bool = True
    enable_translate: bool = True
    enable_inpaint: bool = True
    # 是否在 OCR 后进行字体检测（默认不启用）
    ocr_font_detect: bool = False
    ocr_text_postprocess: str = OCRTextPostprocess.NONE
    ocr_llm_page_level: bool = False
    ocr_llm_mask_non_text: bool = True
    ocr_llm_sort_reading_order: bool = True
    textdetector_params: Dict = field(default_factory=lambda: dict())
    ocr_params: Dict = field(default_factory=lambda: dict())
    translator_params: Dict = field(default_factory=lambda: dict())
    llm_profiles: List[LLMProfile] = field(default_factory=lambda: list())
    codex_models: Dict = field(default_factory=dict)
    translator_llm_id: str = ''
    ocr_llm_id: str = ''
    inpaint_llm_id: str = ''
    inpainter_params: Dict = field(default_factory=lambda: dict())
    translate_source: str = '日本語'
    translate_target: str = '简体中文'
    translate_context: str = TranslateContext.Page
    llm_translate_context: str = LLMTranslateContext.PAGE
    llm_prior_context_token_budget: int = 10000
    llm_glossary_path: str = ''
    llm_glossary_mode: str = LLMGlossaryMode.Matching
    llm_translate_vision: bool = False
    llm_translate_summary_memory: bool = False
    llm_translate_overwrite_summary: bool = False

    check_need_inpaint: bool = True
    empty_runcache: bool = False
    finish_code: int = 15

    def get_params(self, module_key: str, for_saving=False) -> dict:
        d = self[module_key + '_params']
        if not for_saving:
            return d
        sd = {}
        for module_key, module_params in d.items():
            if module_params is None:
                continue
            saving_module_params = {}
            sd[module_key] = saving_module_params
            for pk, pv in module_params.items():
                if pk in {'description'}:
                    continue
                if pk.startswith('__'):
                    continue
                if isinstance(pv, dict) and 'value' in pv:
                    # UI param metadata stores the saved value under "value";
                    # plain dict params are already the user's persisted value.
                    pv = pv['value']
                saving_module_params[pk] = pv
        return sd

    def get_saving_params(self, to_dict=True):
        params = copy.copy(self)
        params.ocr_params = self.get_params('ocr', for_saving=True)
        params.inpainter_params = self.get_params('inpainter', for_saving=True)
        params.textdetector_params = self.get_params('textdetector', for_saving=True)
        params.translator_params = self.get_params('translator', for_saving=True)
        params.llm_profiles = self.get_saving_llm_profiles()
        if to_dict:
            return params.__dict__
        return params

    def get_saving_llm_profiles(self):
        profiles = []
        secret_store = SecretStore()
        for profile in self.llm_profiles:
            saving_profile = profile_to_dict(profile)
            if 'api_key' in saving_profile:
                saving_profile['api_key'] = secret_store.prepare_for_save(
                    saving_profile.get('id', ''),
                    saving_profile.get('api_key', ''),
                )
            profiles.append(saving_profile)
        return profiles
    
    def stage_enabled(self, idx: int):
        if idx == 0:
            return self.enable_detect
        elif idx == 1:
            return self.enable_ocr
        elif idx == 2:
            return self.enable_translate
        elif idx == 3:
            return self.enable_inpaint
        else:
            raise Exception(f'not supported stage idx: {idx}')

    def set_stage_enabled(self, idx: int, enabled: bool):
        stage_attrs = (
            'enable_detect',
            'enable_ocr',
            'enable_translate',
            'enable_inpaint',
        )
        if idx < 0 or idx >= len(stage_attrs):
            raise Exception(f'not supported stage idx: {idx}')
        stage_attr = stage_attrs[idx]
        setattr(self, stage_attr, bool(enabled))
        self.update_finish_code()
        
    def all_stages_disabled(self):
        return (self.enable_detect or self.enable_ocr or self.enable_translate or self.enable_inpaint) is False

    def __post_init__(self) -> None:
        for setting_name, default in (
            ('ocr_llm_page_level', False),
            ('ocr_llm_mask_non_text', True),
            ('ocr_llm_sort_reading_order', True),
            ('llm_translate_vision', False),
            ('llm_translate_summary_memory', False),
            ('llm_translate_overwrite_summary', False),
        ):
            if type(getattr(self, setting_name)) is not bool:
                LOGGER.warning(
                    f'Discard invalid module.{setting_name} config: expected a boolean.'
                )
                setattr(self, setting_name, default)
        if self.ocr_text_postprocess not in OCRTextPostprocess.Valid:
            self.ocr_text_postprocess = OCRTextPostprocess.NONE
        if self.translate_context not in TranslateContext.Valid:
            self.translate_context = TranslateContext.Page
        if self.llm_translate_context not in LLMTranslateContext.Valid:
            self.llm_translate_context = LLMTranslateContext.PAGE
        if not isinstance(self.llm_glossary_path, str):
            self.llm_glossary_path = ''
        if self.llm_glossary_mode not in LLMGlossaryMode.Valid:
            self.llm_glossary_mode = LLMGlossaryMode.Matching
        if (
            not isinstance(self.llm_prior_context_token_budget, int)
            or isinstance(self.llm_prior_context_token_budget, bool)
            or self.llm_prior_context_token_budget <= 0
        ):
            self.llm_prior_context_token_budget = 10000
        if not isinstance(self.llm_profiles, list):
            LOGGER.warning('Discard invalid LLM profile list.')
            self.llm_profiles = []
        self.llm_profiles = (
            load_profiles(self.llm_profiles) if self.llm_profiles
            else [*default_profiles(), default_codex_profile()]
        )
        if not isinstance(self.translator_params, dict):
            LOGGER.warning('Discard invalid translator params config: expected a dictionary.')
            self.translator_params = {}
        self.codex_models = normalize_codex_models(self.codex_models)
        sync_codex_profile(profile_by_id(self.llm_profiles, 'codex'), self.codex_models)
        if (not self.translator_llm_id or not profile_by_id(self.llm_profiles, self.translator_llm_id)) and self.llm_profiles:
            self.translator_llm_id = self.llm_profiles[0].id
        if (not self.ocr_llm_id or not profile_by_id(self.llm_profiles, self.ocr_llm_id)) and self.llm_profiles:
            self.ocr_llm_id = self.llm_profiles[0].id
        if (not self.inpaint_llm_id or not profile_by_id(self.llm_profiles, self.inpaint_llm_id)) and self.llm_profiles:
            self.inpaint_llm_id = self.llm_profiles[0].id
        self.update_finish_code()

    def update_finish_code(self):
        self.finish_code = self.enable_detect * RunStatus.FIN_DET + \
            self.enable_ocr * RunStatus.FIN_OCR + \
                self.enable_translate * RunStatus.FIN_TRANSLATE + \
                    self.enable_inpaint * RunStatus.FIN_INPAINT
        

@nested_dataclass
class DrawPanelConfig(Config):
    """Recover optional drawing settings independently when loading saved data.

    >>> DrawPanelConfig().magicwand_tolerance
    32
    """

    pentool_color: List = field(default_factory=lambda: [0, 0, 0])
    pentool_width: float = 30.
    pentool_shape: int = 0
    inpainter: str = 'lama_large_512px'
    inpaint_llm_id: str = ''
    inpaint_llm_model: str = ''
    inpaint_prompt_override: str = ''
    inpainter_width: float = 30.
    inpainter_shape: int = 0
    magicwand_tolerance: int = 32
    magicwand_range: int = 0
    magicwand_fill_mode: int = 0
    current_tool: int = 0
    rectool_auto: bool = False
    rectool_use_mask: bool = True
    rectool_method: int = 0
    recttool_dilate_ksize: int = 2
    shape_fill_shape: str = 'rectangle'
    shape_fill_color: str = '#ffffff'
    shape_fill_alpha: int = 255
    shape_border_enabled: bool = False
    shape_border_width: int = 5
    shape_border_color: str = '#000000'

    def __post_init__(self) -> None:
        if not isinstance(self.rectool_use_mask, bool):
            LOGGER.warning('Discard invalid drawpanel.rectool_use_mask config.')
            self.rectool_use_mask = True
        if not isinstance(self.shape_border_enabled, bool):
            LOGGER.warning('Discard invalid drawpanel.shape_border_enabled config.')
            self.shape_border_enabled = False
        for name, default in (
            ('inpainter', 'lama_large_512px'),
            ('inpaint_llm_id', ''),
            ('inpaint_llm_model', ''),
            ('inpaint_prompt_override', ''),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or (name == 'inpainter' and not value.strip()):
                LOGGER.warning('Discard invalid drawpanel.%s config.', name)
                setattr(self, name, default)
        if self.shape_fill_shape not in ('rectangle', 'ellipse'):
            LOGGER.warning('Discard invalid drawpanel.shape_fill_shape %r.', self.shape_fill_shape)
            self.shape_fill_shape = 'rectangle'
        if (
            not isinstance(self.shape_fill_color, str)
            or re.fullmatch(r'#[0-9a-fA-F]{6}', self.shape_fill_color) is None
        ):
            LOGGER.warning('Discard invalid drawpanel.shape_fill_color %r.', self.shape_fill_color)
            self.shape_fill_color = '#ffffff'
        if (
            not isinstance(self.shape_border_color, str)
            or re.fullmatch(r'#[0-9a-fA-F]{6}', self.shape_border_color) is None
        ):
            LOGGER.warning('Discard invalid drawpanel.shape_border_color %r.', self.shape_border_color)
            self.shape_border_color = '#000000'
        for name, default, minimum, maximum in (
            ('shape_fill_alpha', 255, 0, 255),
            ('shape_border_width', 5, 1, 1000),
            ('inpainter_shape', 0, 0, 2),
            ('magicwand_tolerance', 32, 0, 255),
            ('magicwand_range', 0, -50, 50),
            ('magicwand_fill_mode', 0, 0, 2),
        ):
            raw = getattr(self, name)
            try:
                value = int(raw)
                if isinstance(raw, float) and raw != value:
                    raise ValueError('Expected an integer.')
            except (TypeError, ValueError, OverflowError):
                LOGGER.warning('Discard invalid drawpanel.%s %r.', name, raw)
                value = default
            if not minimum <= value <= maximum:
                LOGGER.warning('Discard out-of-range drawpanel.%s %r.', name, raw)
                value = (
                    default if name in ('inpainter_shape', 'magicwand_fill_mode')
                    else min(max(value, minimum), maximum)
                )
            setattr(self, name, value)

@nested_dataclass
class PackageManagerConfig(Config):
    auto_install_missing_packages: bool = True
    installer_backend: str = 'auto'
    extra_install_args: str = ''

@nested_dataclass
class NetworkMirrorsConfig(Config):
    huggingface: Optional[str] = None
    pypi: Optional[str] = None


@nested_dataclass
class AutoTateChuYokoConfig(Config):
    """Settings reserved for automatic tate-chu-yoko detection.

    >>> AutoTateChuYokoConfig().enabled
    False
    """

    enabled: bool = False
    max_length: int = 4
    include_numbers: bool = True
    include_letters: bool = False
    additional_chars: str = ''

    def allowed_characters(self) -> frozenset[str]:
        """Return the configured character categories as one lookup set.

        >>> AutoTateChuYokoConfig(include_letters=True).allowed_characters() >= {'A', 'z'}
        True
        """
        characters = set(self.additional_chars)
        if self.include_numbers:
            characters.update(string.digits)
        if self.include_letters:
            characters.update(string.ascii_letters)
        return frozenset(characters)

    def __post_init__(self) -> None:
        for setting in fields(self):
            value = getattr(self, setting.name)
            valid = type(value) is setting.type
            if setting.name == 'max_length':
                valid = valid and 1 <= value <= 99
            if not valid:
                LOGGER.warning(
                    f'Discard invalid auto_tate_chu_yoko.{setting.name} config.'
                )
                setattr(self, setting.name, setting.default)


@nested_dataclass
class ProgramConfig(Config):

    module: ModuleConfig = field(default_factory=lambda: ModuleConfig())
    package_manager: PackageManagerConfig = field(default_factory=lambda: PackageManagerConfig())
    mirrors: NetworkMirrorsConfig = field(default_factory=lambda: NetworkMirrorsConfig())
    drawpanel: DrawPanelConfig = field(default_factory=lambda: DrawPanelConfig())
    auto_tate_chu_yoko: AutoTateChuYokoConfig = field(default_factory=AutoTateChuYokoConfig)
    font_backend: Dict[str, str] = field(default_factory=lambda: {
        'windows': 'default', 'macos': 'default',
    })
    compact_vertical_punctuation_spacing: bool = True
    quick_insert_characters: str = '『』「」♥♡★☆※♩♬'
    global_fontformat: FontFormat = field(default_factory=lambda: FontFormat())
    recent_proj_list: List = field(default_factory=lambda: list())
    show_page_list: bool = False
    show_llm_page_summary: bool = True
    expand_llm_page_summary: bool = field(default_factory=lambda: not is_portable())
    show_llm_compact_memory: bool = True
    expand_llm_compact_memory: bool = field(default_factory=lambda: not is_portable())
    imgtrans_paintmode: bool = False
    imgtrans_textedit: bool = True
    imgtrans_textblock: bool = True
    # The page's original shown beside the editor canvas.
    imgtrans_reference: bool = True
    mask_transparency: float = 0.
    original_transparency: float = 0.
    open_recent_on_startup: bool = True 
    check_update_on_startup: bool = True
    spellcheck_enabled: bool = False
    spellcheck_external_dict_path: str = ""
    spellcheck_repo_dicts: str = ""
    spellcheck_distance: int = 1
    spellcheck_on_source_enabled: bool = False
    show_textdetector_tool: bool = True
    show_ocr_tool: bool = True
    show_translator_tool: bool = True
    show_inpainter_tool: bool = True
    run_pipeline_mode: str = 'pipeline'
    render_without_text_style_update: bool = False

    let_fntsize_flag: int = 0
    let_fntstroke_flag: int = 0
    let_fntcolor_flag: int = 0
    let_fnt_scolor_flag: int = 0
    let_fnteffect_flag: int = 1
    let_alignment_flag: int = 0
    let_writing_mode_flag: int = 0
    let_family_flag: int = 0
    let_autolayout_flag: bool = True
    let_letter_case: str = OCRTextPostprocess.NONE
    let_show_only_custom_fonts_flag: bool = False
    let_textstyle_indep_flag: bool = False
    text_styles_path: str = osp.join(shared.DEFAULT_TEXTSTYLE_DIR, 'default.json')

    fsearch_case: bool = False
    fsearch_whole_word: bool = False
    fsearch_regex: bool = False
    fsearch_range: int = 0
    gsearch_case: bool = False
    gsearch_whole_word: bool = False
    gsearch_regex: bool = False
    gsearch_range: int = 0

    darkmode: bool = False
    fold_textarea: bool = False
    show_source_text: bool = True
    show_trans_text: bool = True
    ocr_sublist: List = field(default_factory=lambda: list())
    restore_ocr_empty: bool = False
    pre_mt_sublist: List = field(default_factory=lambda: list())
    mt_sublist: List = field(default_factory=lambda: list())
    tidy_manga_punctuation: bool = True
    manga_comma_to_space: bool = False
    display_lang: str = field(default_factory=lambda: shared.DEFAULT_DISPLAY_LANG) # to always apply shared.DEFAULT_DISPLAY_LANG
    imgsave_quality: int = 100
    imgsave_ext: str = '.png'
    intermediate_imgsave_ext: str = '.png'
    show_text_style_preset: bool = True
    expand_tstyle_panel: bool = True
    show_text_effect_panel: bool = True
    expand_teffect_panel: bool = True
    text_advanced_format_panel: bool = True
    expand_tadvanced_panel: bool = field(default_factory=lambda: not is_portable())
    text_transform_panel: bool = True
    expand_ttransform_panel: bool = field(default_factory=lambda: not is_portable())
    excluded_fonts: List[str] = field(default_factory=list)
    custom_colors: List[str] = field(default_factory=list)

    @staticmethod
    def load(cfg_path: str) -> 'ProgramConfig':
        config, _ = ProgramConfig._decode(Path(cfg_path).read_bytes())
        return config

    @staticmethod
    def _decode(contents: bytes, *, stage: bool = False) -> tuple['ProgramConfig', list[str]]:
        """Decode persisted settings and identify broken sections that need a backup.

        >>> settings, discarded = ProgramConfig._decode(b'{"darkmode": true}')
        >>> settings.darkmode, discarded
        (True, [])
        """
        config_dict = json.loads(contents.decode('utf-8-sig'))
        if not isinstance(config_dict, dict):
            raise ValueError('配置文件的根节点应为对象')
        if stage:
            # prepare_stage writes all four flags explicitly. Falling back to
            # the application's defaults here would start every module.
            module = config_dict.get('module')
            names = ('enable_detect', 'enable_ocr', 'enable_translate', 'enable_inpaint')
            if not isinstance(module, dict) or not all(type(module.get(name)) is bool for name in names):
                raise ValueError('阶段配置缺少有效的工序开关')
            if module['enable_translate'] and not module.get('translator'):
                raise ValueError('阶段配置缺少翻译器')
        # A broken section must not discard the other sections, or reach
        # Config.merge() as a list in place of a nested config object.
        discarded = []
        for section in ('module', 'package_manager', 'mirrors', 'drawpanel', 'auto_tate_chu_yoko'):
            if section in config_dict and not isinstance(config_dict[section], dict):
                LOGGER.warning('Discard invalid %s config: expected an object.', section)
                del config_dict[section]
                discarded.append(section)
        if 'text_styles_path' in config_dict and not isinstance(config_dict['text_styles_path'], str):
            LOGGER.warning('Discard invalid text_styles_path config: expected a path.')
            del config_dict['text_styles_path']
            discarded.append('text_styles_path')

        for key in ('tidy_manga_punctuation', 'manga_comma_to_space'):
            if key in config_dict and not isinstance(config_dict[key], bool):
                LOGGER.warning('Discard invalid %s config: expected a boolean.', key)
                config_dict.pop(key)

        font_backend = config_dict.get('font_backend', {})
        if not isinstance(font_backend, Mapping):
            LOGGER.warning('Discard invalid font_backend config: expected an object.')
            font_backend = {}
        validated_backends = {}
        for name, choices in (
            ('windows', ('default', 'gdi', 'freetype')),
            ('macos', ('default', 'freetype')),
        ):
            value = font_backend.get(name, 'default')
            if not isinstance(value, str) or value not in choices:
                LOGGER.warning('Discard invalid font_backend.%s config: %r.', name, value)
                value = 'default'
            validated_backends[name] = value
        for name in font_backend.keys() - validated_backends.keys():
            LOGGER.warning('Discard unknown font_backend.%s config.', name)
        config_dict['font_backend'] = validated_backends

        if not isinstance(config_dict.get('quick_insert_characters', ''), str):
            LOGGER.warning(
                'Discard invalid quick_insert_characters config: expected a string.'
            )
            config_dict.pop('quick_insert_characters')

        if 'excluded_fonts' in config_dict:
            excluded_fonts = config_dict['excluded_fonts']
            if not isinstance(excluded_fonts, list):
                LOGGER.warning(
                    'Discard invalid excluded_fonts config: expected a list of font names.'
                )
                config_dict.pop('excluded_fonts')
            else:
                normalized_fonts = sorted(
                    {
                        font
                        for font in excluded_fonts
                        if isinstance(font, str) and font.strip()
                    },
                    key=str.casefold,
                )
                if len(normalized_fonts) != len(excluded_fonts):
                    LOGGER.warning(
                        'Discard invalid or duplicate entries in excluded_fonts config.'
                    )
                config_dict['excluded_fonts'] = normalized_fonts

        if 'custom_colors' in config_dict:
            custom_colors = config_dict['custom_colors']
            if not isinstance(custom_colors, list):
                LOGGER.warning(
                    'Discard invalid custom_colors config: expected a list of colors.'
                )
                config_dict.pop('custom_colors')
            else:
                valid_colors = []
                for color in custom_colors:
                    if isinstance(color, str) and re.fullmatch(
                        r'#[0-9a-fA-F]{6}', color
                    ):
                        valid_colors.append(color)
                    else:
                        LOGGER.warning(
                            'Discard invalid entry in custom_colors config: %r.',
                            color,
                        )
                config_dict['custom_colors'] = valid_colors

        if 'module' in config_dict:
            module_cfg = config_dict['module']
            if 'translate_context' not in module_cfg and 'translate_by_textblock' in module_cfg:
                module_cfg['translate_context'] = (
                    TranslateContext.TextBlock
                    if module_cfg['translate_by_textblock']
                    else TranslateContext.Page
                )
            if module_cfg.get('textdetector') == 'rtdetr_v2':
                module_cfg['textdetector'] = 'ctbd'
            if 'textdetector_params' in module_cfg:
                params = module_cfg['textdetector_params']
                if 'rtdetr_v2' in params:
                    params['ctbd'] = params.pop('rtdetr_v2')

        effect_notices = set()
        if 'global_fontformat' in config_dict:
            global_fontformat = config_dict['global_fontformat']
            if isinstance(global_fontformat, Mapping):
                normalized, notices = normalize_fontformat_effect_payload(
                    global_fontformat
                )
                config_dict['global_fontformat'] = normalized
                effect_notices.update(notices)
            else:
                LOGGER.warning(
                    'Ignoring invalid global FontFormat config %r.',
                    global_fontformat,
                )
                config_dict.pop('global_fontformat')
        warn_ignored_legacy_effects(effect_notices, 'program config')

        config = ProgramConfig(**config_dict)
        portable_effects = without_project_raster_effects(
            config.global_fontformat.text_effects
        )
        if portable_effects != config.global_fontformat.text_effects:
            LOGGER.warning(
                'Discard project-only raster effects from global FontFormat.'
            )
            config.global_fontformat.text_effects = portable_effects
        return config, discarded
    

pcfg = ProgramConfig()
text_styles: List[FontFormat] = []
active_format: FontFormat = None
# Only the bytes from the failed load may be replaced after making a backup.
# None as the expected contents means that reading or backing up failed.
_protected_config: Optional[tuple[Path, Optional[bytes]]] = None

def load_textstyle_from(p: str, raise_exception = False):

    if not osp.exists(p):
        LOGGER.warning(f'Text style {p} does not exist.')
        return

    try:
        with open(p, 'r', encoding='utf8') as f:
            style_list = json.loads(f.read())
            styles_loaded = []
            effect_notices = set()
            for style in style_list:
                try:
                    normalized, notices = (
                        normalize_fontformat_effect_payload(style)
                    )
                    effect_notices.update(notices)
                    style_format = FontFormat(**normalized)
                    portable_effects = without_project_raster_effects(
                        style_format.text_effects
                    )
                    if portable_effects != style_format.text_effects:
                        LOGGER.warning(
                            'Discard project-only raster effects from text style.'
                        )
                        style_format.text_effects = portable_effects
                    styles_loaded.append(style_format)
                except Exception:
                    LOGGER.warning(f'Skip invalid text style: {style}')
            warn_ignored_legacy_effects(effect_notices, 'text styles')
    except Exception as e:
        LOGGER.error(f'Failed to load text style from {p}: {e}')
        if raise_exception:
            raise e
        return

    global text_styles, pcfg
    if len(text_styles) > 0:
        text_styles.clear()
    text_styles.extend(styles_loaded)
    pcfg.text_styles_path = p

def _portable_choices(config: ProgramConfig, *, stage: bool = False) -> str:
    """Map obsolete selections to local modules while retaining inactive settings.

    Report substitutions for active stages so workers never silently run a
    different model. The editor can recover and let the user check its choices.

    >>> old = ProgramConfig()
    >>> old.module.ocr = 'mit48px'
    >>> 'Manga OCR' in _portable_choices(old)
    True
    >>> _portable_choices(old)
    ''
    """
    module = config.module
    steps = {'textdetector': ('检测', module.enable_detect), 'ocr': ('识别', module.enable_ocr),
             'inpainter': ('修补', module.enable_inpaint), 'translator': ('翻译', module.enable_translate)}
    def available(kind: str, name: str) -> bool:
        if name in PORTABLE_MODULES[kind]:
            return True
        if is_portable() or not isinstance(name, str) or not name:
            return False
        # The standalone editor also accepts registered third-party modules.
        from ballontranslator.modules import MODULETYPE_TO_REGISTRIES
        return MODULETYPE_TO_REGISTRIES[kind].get(name) is not None

    changes = []
    for kind, choices in PORTABLE_MODULES.items():
        if not available(kind, getattr(module, kind)):
            title, enabled = steps[kind]
            LOGGER.warning('旧版%s模块不可用，恢复本机选项 %s。', title, choices[0])
            setattr(module, kind, choices[0])
            if not stage or enabled:
                changes.append(f'{title}改为 {module_display_name(choices[0])}')
    if not available('inpainter', config.drawpanel.inpainter):
        config.drawpanel.inpainter = module.inpainter
        if not stage:
            changes.append('画笔改为 ' + module_display_name(module.inpainter))
    if (module.translator == 'LLMTranslator' and module.translator_llm_id != QWEN_PROFILE
            and (not stage or module.enable_translate)):
        changes.append('翻译改用本机 ' + module_display_name('LLMTranslator'))
    # A missing or reset profile must never select the first cloud provider.
    if profile_by_id(module.llm_profiles, QWEN_PROFILE) is None:
        LOGGER.warning('便携版缺少本机 Qwen 配置，已补回 local-manga。')
        module.llm_profiles.append(LLMProfile(
            id=QWEN_PROFILE, name='本机 Qwen3.5-4B', backend='openai',
            base_url=LOCAL_OLLAMA_URL + '/v1', require_api_key=False,
            model=QWEN_MODEL, model_options=[QWEN_MODEL], thinking_level='Disabled',
            max_tokens=1024, temperature=0.2, json_schema_response_format=True,
        ))
    module.translator_llm_id = QWEN_PROFILE
    if not changes:
        return ''
    return '旧配置中的部分选项已停用。' + '，'.join(changes) + '。请确认后再运行。'


def load_config(config_path: Optional[str] = None, *, stage: bool = False) -> Optional[str]:
    """Load settings and return a recovery notice for the launching UI, if any."""
    global _protected_config
    _protected_config = None
    if config_path is None:
        config_path = shared.CONFIG_PATH
    if config_path != shared.CONFIG_PATH:
        shared.CONFIG_PATH = config_path
        LOGGER.info(f'Using specified config file at {shared.CONFIG_PATH}')

    path = Path(shared.CONFIG_PATH)
    notice = None
    try:
        contents = path.read_bytes()
    except FileNotFoundError:
        if stage:
            _protected_config = (path, None)
            notice = f'找不到本次任务的阶段配置 {path}。'
        else:
            LOGGER.info(f'{path} does not exist, new config file will be created.')
        config = ProgramConfig()
    except OSError as error:
        _protected_config = (path, None)
        notice = f'无法读取配置文件 {path}（{error}）。本次使用临时默认设置，配置文件已暂停写入。请恢复读取权限后重新启动。'
        config = ProgramConfig()
    else:
        try:
            config, discarded = ProgramConfig._decode(contents, stage=stage)
            damage = ('无效的配置项 ' + '、'.join(discarded)) if discarded else None
        except Exception as error:
            LOGGER.exception('Failed to decode config %s', path)
            damage = str(error)
            config = ProgramConfig()
        if damage is not None:
            prefix = f'{path.name}.损坏-{datetime.now():%Y%m%d-%H%M%S}-'
            backup_path = None
            try:
                with NamedTemporaryFile(dir=path.parent, prefix=prefix, delete=False) as backup:
                    backup_path = Path(backup.name)
                    backup.write(contents)
                    backup.flush()
                    os.fsync(backup.fileno())
            except OSError as error:
                _protected_config = (path, None)
                if backup_path is not None:
                    try:
                        backup_path.unlink(missing_ok=True)
                    except OSError as cleanup_error:
                        LOGGER.warning('备份未完成，无法移除 %s: %s', backup_path, cleanup_error)
                notice = f'配置文件 {path} 部分或全部损坏，备份失败（{error}）。已暂停写入，请检查目录权限和可用空间后重新启动。'
            else:
                _protected_config = (path, contents)
                notice = f'配置文件 {path} 部分或全部损坏（{damage}）。原文件已备份到 {backup_path}。无法读取的设置已恢复默认，请在开始翻译前检查设置。'
    warning = _portable_choices(config, stage=stage)
    if warning:
        notice = ' '.join(filter(None, (notice, warning)))
    elif notice and not stage and config.module.translator == 'LocalSakura':
        notice += f' 当前翻译器为本机 {module_display_name(config.module.translator)}。'
    if notice:
        LOGGER.warning(notice)

    global pcfg
    pcfg.merge(config)

    p = pcfg.text_styles_path
    if not osp.exists(pcfg.text_styles_path):
        dp = osp.join(shared.DEFAULT_TEXTSTYLE_DIR, 'default.json')
        if p != dp and osp.exists(dp):
            p = dp
            LOGGER.warning(f'Text style {p} does not exist, use the default from {dp}.')
        else:
            with open(dp, 'w', encoding='utf8') as f:
                f.write(json.dumps([],  ensure_ascii=False))
            LOGGER.info(f'New text style file created at {dp}.')
    load_textstyle_from(p)
    return notice


def json_dump_program_config(obj, **kwargs):
    def _default(obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        elif isinstance(obj, ModuleConfig):
            return obj.get_saving_params()
        serializer = getattr(obj, 'to_serializable_dict', None)
        if serializer is not None:
            return serializer()
        return obj.__dict__
    return json.dumps(obj, default=lambda o: _default(o), ensure_ascii=False, **kwargs)


def save_config() -> bool:
    global _protected_config
    path = Path(shared.CONFIG_PATH)
    temporary = None
    recovering = _protected_config is not None and _protected_config[0] == path
    try:
        if recovering and _protected_config[1] is None:
            LOGGER.error('配置文件 %s 尚未备份。请重新启动以读取原文件。', path)
            return False
        pcfg.global_fontformat.text_effects = without_project_raster_effects(
            pcfg.global_fontformat.text_effects
        )
        serialized = json_dump_program_config(pcfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', encoding='utf8', dir=path.parent,
                                prefix=path.name + '.', suffix='.tmp', delete=False) as f:
            temporary = Path(f.name)
            f.write(serialized)
        if recovering and path.read_bytes() != _protected_config[1]:
            LOGGER.error('配置文件 %s 已被更改。请重新启动以读取原文件。', path)
            return False
        os.replace(temporary, path)
    except Exception:
        LOGGER.exception('Failed to save config to %s', path)
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as error:
                LOGGER.warning('Failed to remove temporary config %s: %s', temporary, error)
    if recovering:
        _protected_config = None
    LOGGER.debug('Config saved')
    return True

def save_text_styles(raise_exception = False):
    global pcfg, text_styles
    try:
        for style in text_styles:
            style.text_effects = without_project_raster_effects(
                style.text_effects
            )
        style_dir = osp.dirname(pcfg.text_styles_path)
        if not osp.exists(style_dir):
            os.makedirs(style_dir)
        tmp_save_tgt = pcfg.text_styles_path + '.tmp'
        with open(tmp_save_tgt, 'w', encoding='utf8') as f:
            f.write(json_dump_nested_obj(text_styles))

    except Exception as e:
        LOGGER.error(f'Failed save text style to {tmp_save_tgt}: {e}')
        LOGGER.error(traceback.format_exc())
        if raise_exception:
            raise e
        return False

    os.replace(tmp_save_tgt, pcfg.text_styles_path)
    LOGGER.info('Text style saved')
    return True
