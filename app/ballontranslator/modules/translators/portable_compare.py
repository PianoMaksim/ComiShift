"""Translate a chapter's text again without writing into its project."""
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from threading import Event

from ballontranslator.modules import TRANSLATORS
from ballontranslator.modules.translators.base import translate_page_blocks
from ballontranslator.utils.chapter_glossary import CHAPTER_GLOSSARY
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.portable_models import QWEN_PROFILE, release_ollama
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


def prepare_page(project_dir: str | Path, page_name: str, blocks: tuple[TextBlock, ...] | None = None) -> ProjImgTrans:
    """Read chapter context once, using the editor's captured blocks when supplied."""
    folder = Path(project_dir)
    project_file = folder / f"imgtrans_{folder.name}.json"
    data = json.loads(project_file.read_text(encoding="utf-8-sig"))
    # A vision request reads its page image on demand.
    data["current_img"] = None
    if blocks is not None:
        data["pages"][page_name] = list(blocks)
    project = ProjImgTrans()
    project.directory = str(folder)
    project.load_from_dict(data)
    if page_name not in project.pages:
        raise ValueError(f"在工程目录中未找到当前页面：{page_name}")
    project.current_img = page_name
    return project


def translate_box(folder: Path, page_name: str, box: int, glossary: str, stop_event: Event) -> str:
    """Translate one saved text box again with the configured translator and an unsaved glossary.

    ``box`` counts from 1. The translator reads ``glossary`` from a temporary
    file in place of the chapter's, with the chapter's earlier pages as context;
    neither the project nor the glossary of the chapter is written.
    """
    project = prepare_page(folder, page_name)
    blocks = project.pages[page_name]
    if not 0 < box <= len(blocks) or not blocks[box - 1].get_text().strip():
        raise ValueError(f"{page_name} 的第 {box} 个文字框已经变了，请关掉人名表重新打开。")
    block = blocks[box - 1]
    key = pcfg.module.translator
    translator = TRANSLATORS.resolve_module(key)(pcfg.module.translate_source, pcfg.module.translate_target,
                                                raise_unsupported_lang=False,
                                                **(pcfg.module.translator_params.get(key) or {}))
    with tempfile.TemporaryDirectory(prefix="names-") as directory:
        path = Path(directory) / CHAPTER_GLOSSARY
        path.write_text(glossary, encoding="utf-8")
        translator.glossary_override = str(path)
        try:
            if hasattr(translator, "set_stop_event"):
                translator.set_stop_event(stop_event)
            translator.translate_textblk_lst([block], project=project, page_key=page_name)
        finally:
            # Only this instance's state goes. Unlike translate_snapshot, the server keeps the model
            # loaded, as a box translated in the editor leaves it; the queue frees it before its stages.
            translator.unload_model()
    if not (block.translation or "").strip():
        raise ValueError("模型没有给出译文，请再试一次。")
    return block.translation


def translate_snapshot(model_key: str, project: ProjImgTrans, stop_event: Event) -> list[str]:
    """Translate into independent blocks. No model sees another model's answers."""
    page_name = project.current_img
    blocks = deepcopy(project.pages[page_name])

    translator_class = TRANSLATORS.resolve_module(model_key)
    translator = translator_class("日本語", "简体中文", **(pcfg.module.translator_params.get(model_key) or {}))
    try:
        translator.set_stop_event(stop_event)
        if model_key == "LLMTranslator":
            translator.profile_id_override = QWEN_PROFILE
        translate_page_blocks(translator, blocks, project=project, page_key=page_name)
        if any(not block.keep_original and block.get_text().strip() and not (block.translation or "").strip()
               for block in blocks):
            raise ValueError("模型返回的译文缺失，请重新对比此页。")
        return [block.translation for block in blocks]
    finally:
        translator.unload_model()
        release_ollama()
