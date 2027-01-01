"""Offline Japanese-to-Chinese dialogue models with their native text protocols."""

import os
from threading import Event
from typing import Optional

import requests

from ballontranslator.utils.chapter_glossary import chapter_glossary_path
from ballontranslator.utils.config import LLMTranslateContext, RunStatus, pcfg
from ballontranslator.utils.portable_models import LOCAL_OLLAMA_URL, is_ollama_repeat_limit, module_display_name
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ..context.glossary import GlossaryEntry, load_glossary, select_glossary
from ..context.token_usage import fallback_token_count
from ..exceptions import LLMRequestStopped, LLMUserActionRequiredError, PageTranslationError
from .base import BaseTranslator, punctuation_only, register_translator, text_weight


CONTEXT_TOKENS = 4096
OUTPUT_TOKENS = 1024
MAX_LINES = 10  # Upper end of the GalTransl model card's recommended passage size.
History = list[tuple[str, str]]


class _GroupError(Exception):
    """A request can be retried with fewer dialogue lines."""


def _turn(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def _sakura_user(source: str, terms: str) -> str:
    if terms:
        return f"根据以下术语表（可以为空）：\n{terms}\n将下面的日文文本根据对应关系和备注翻译成中文：{source}"
    return "将下面的日文文本翻译成中文：" + source


class _LocalNovelTranslator(BaseTranslator):
    """Translate a passage completely before BaseTranslator publishes any block.

    >>> LocalSakura('日本語', '简体中文').translate([])
    []
    """

    model: str
    temperature: float
    top_p: float
    stop_event: Optional[Event] = None

    def _setup_translator(self) -> None:
        self.lang_map.update({'日本語': 'ja', '简体中文': 'zh-CN'})

    def is_computational_intensive(self) -> bool:
        # The private service uses the same GPU as OCR and inpainting.
        return True

    def set_stop_event(self, event: Optional[Event]) -> None:
        self.stop_event = event

    def _history(self, project: Optional[ProjImgTrans], page_key: Optional[str]) -> History:
        if project is None or not page_key or pcfg.module.llm_translate_context != LLMTranslateContext.HISTORY:
            return []
        remaining = pcfg.module.llm_prior_context_token_budget
        recent = []
        for index in range(project.pagename2idx(page_key) - 1, -1, -1):
            previous = project.idx2pagename(index)
            if not project.get_page_progress(previous, RunStatus.FIN_TRANSLATE):
                break
            if project._image_info[previous].get('translation_target', self.lang_target) != self.lang_target:
                break
            blocks = [b for b in project.pages[previous][:] if not b.keep_original]
            ids, sources, _ = self._prepare_textblock_sources(blocks)
            targets = [blocks[i].translation for i in ids]
            if any(not target or not target.strip() for target in targets):
                break
            for source, target in reversed(list(zip(sources, targets))):
                remaining -= fallback_token_count(source + '\n' + target + '\n')
                if remaining < 0:
                    return recent[::-1]
                recent.append((source, target))
        return recent[::-1]

    def _prompt(self, lines: list[str], terms: str, history: History) -> str:
        raise NotImplementedError

    def _generate(self, client: requests.Session, endpoint: str, prompt: str) -> dict:
        try:
            reply = client.post(endpoint, json={
                'model': self.model, 'raw': True, 'prompt': prompt, 'stream': False,
                'options': {
                    'num_ctx': CONTEXT_TOKENS, 'num_predict': OUTPUT_TOKENS,
                    'temperature': self.temperature, 'top_p': self.top_p,
                    'stop': ['<|im_end|>', '<|im_start|>', '<|endoftext|>'],
                },
            }, timeout=(5, 240), allow_redirects=False)
            if 300 <= reply.status_code < 400:
                raise LLMUserActionRequiredError(f'{self.model} 的本机接口返回了重定向，请检查 Ollama 地址。')
            if reply.status_code >= 400:
                try:
                    body = reply.json()
                    detail = body.get('error') if isinstance(body, dict) else None
                except ValueError:
                    detail = None
                if is_ollama_repeat_limit(reply.status_code, detail):
                    raise _GroupError(f'{module_display_name(self.name)} 翻译单句仍重复生成相同内容，请检查原文或换模型重翻。')
                if detail:
                    raise LLMUserActionRequiredError(f'{self.model} 本机翻译失败：{detail}')
            reply.raise_for_status()
            return reply.json()
        except (requests.RequestException, ValueError) as exc:
            raise LLMUserActionRequiredError(f'{self.model} 本机翻译请求失败：{exc}') from exc

    def _group(self, lines: list[str], entries: tuple[GlossaryEntry, ...], history: History,
               client: requests.Session, endpoint: str, *, boxes: Optional[list[int]] = None) -> list[str]:
        if self.stop_event is not None and self.stop_event.is_set():
            raise LLMRequestStopped()
        if boxes is None:
            boxes = list(range(1, len(lines) + 1))
        selected = select_glossary(entries, lines, pcfg.module.llm_glossary_mode)
        terms = '\n'.join(f'{e.source}->{e.translation}' + (f' #{e.note}' if e.note else '') for e in selected)
        prompt = self._prompt(lines, terms, history)
        # UTF-8 bytes upper-bound BPE tokens. Keep the entire output budget
        # available and prevent Ollama's automatic truncation of the prompt.
        limit = CONTEXT_TOKENS - OUTPUT_TOKENS
        while history and len(prompt.encode('utf-8')) > limit:
            history = history[1:]
            prompt = self._prompt(lines, terms, history)
        try:
            if len(prompt.encode('utf-8')) > limit:
                raise _GroupError('原文或术语表过长，请缩短后再翻译。')
            result = self._generate(client, endpoint, prompt)
            if self.stop_event is not None and self.stop_event.is_set():
                raise LLMRequestStopped()
            if (not isinstance(result, dict) or result.get('done') is not True
                    or result.get('done_reason') not in ('stop', 'length')):
                raise LLMUserActionRequiredError(f'{self.model} 本机翻译服务未正常完成请求，请检查 Ollama。')
            if result['done_reason'] == 'length':
                raise _GroupError('输出过长，请拆分台词后再翻译。')
            if not isinstance(result.get('response'), str):
                raise LLMUserActionRequiredError(f'{self.model} 本机翻译服务返回格式异常，请检查 Ollama。')
            answer = result['response'].strip()
            translated = [line.strip() for line in answer.splitlines()]
            if '<think>' in answer or '</think>' in answer:
                raise _GroupError('译文含推理标记，请换模型重翻。')
            # Sakura can continue the previous page instead of returning one very
            # short utterance. Retry just once without that history, keeping terms.
            if (isinstance(self, LocalSakura) and history and len(lines) == 1
                    and (len(translated) != 1 or not translated[0]) and text_weight(lines[0]) <= 1):
                return self._group(lines, entries, [], client, endpoint, boxes=boxes)
            if not answer or not all(translated):
                raise _GroupError('译文为空，请检查原文或换模型重翻。')
            if len(translated) != len(lines):
                raise _GroupError('译文行数与原文不符，请检查原文或换模型重翻。')
            return translated
        except _GroupError as exc:
            if self.stop_event is not None and self.stop_event.is_set():
                raise LLMRequestStopped() from None
            if len(lines) == 1:
                raise PageTranslationError(str(exc), boxes[0]) from None
        mid = len(lines) // 2
        return (self._group(lines[:mid], entries, history, client, endpoint, boxes=boxes[:mid])
                + self._group(lines[mid:], entries, history, client, endpoint, boxes=boxes[mid:]))

    def translate(self, text: str | list[str], *, project: Optional[ProjImgTrans] = None,
                  page_key: Optional[str] = None, commit_history_window: bool = False) -> str | list[str]:
        values = [text] if isinstance(text, str) else text
        # Each physical input line maps to exactly one output line. Retain the
        # caller's bubble boundaries even if a manually edited bubble spans lines.
        parts = [value.replace('\r\n', '\n').replace('\r', '\n').split('\n') for value in values]
        if self.stop_event is not None and self.stop_event.is_set():
            raise LLMRequestStopped()
        # Keep the originals in place for the shared punctuation finalizer.
        positions = [(i, j) for i, block in enumerate(parts) for j, line in enumerate(block)
                     if line.strip() and not punctuation_only(line)]
        if not positions:
            return text
        lines = [parts[i][j].strip() for i, j in positions]
        glossary = self.glossary_override or (chapter_glossary_path(project.directory) if project is not None else '')
        entries = load_glossary(glossary)
        history = self._history(project, page_key)
        host = os.environ.get('OLLAMA_HOST', LOCAL_OLLAMA_URL).rstrip('/')
        if '://' not in host:
            host = 'http://' + host
        if host != LOCAL_OLLAMA_URL:
            raise LLMUserActionRequiredError(f'便携版须使用随包的 Ollama，地址为 {LOCAL_OLLAMA_URL}。')
        url = host + '/api/generate'
        translations = []
        with requests.Session() as client:
            client.trust_env = False
            for start in range(0, len(lines), MAX_LINES):
                boxes = [i + 1 for i, _ in positions[start:start + MAX_LINES]]
                translations.extend(self._group(lines[start:start + MAX_LINES], entries, history, client, url,
                                                boxes=boxes))
        if self.stop_event is not None and self.stop_event.is_set():
            raise LLMRequestStopped()
        for (i, j), translation in zip(positions, translations, strict=True):
            parts[i][j] = translation
        result = ['\n'.join(block) for block in parts]
        return result[0] if isinstance(text, str) else result


@register_translator('LocalSakura')
class LocalSakura(_LocalNovelTranslator):
    model = 'sakura-local:7b-iq4-xs'
    temperature = 0.1
    top_p = 0.3
    params = {'description': 'Sakura 7B IQ4_XS · 日译简中'}

    @property
    def supported_src_list(self) -> list[str]:
        return ['日本語']

    @property
    def supported_tgt_list(self) -> list[str]:
        return ['简体中文']

    def _prompt(self, lines: list[str], terms: str, history: History) -> str:
        prompt = _turn('system', '你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。')
        if history:
            prompt += _turn('user', _sakura_user('\n'.join(src for src, _ in history), ''))
            prompt += _turn('assistant', '\n'.join(dst for _, dst in history))
        return prompt + _turn('user', _sakura_user('\n'.join(lines), terms)) + '<|im_start|>assistant\n'


@register_translator('LocalGalTransl')
class LocalGalTransl(_LocalNovelTranslator):
    model = 'galtransl-local:4b-q6-k'
    temperature = 0.3
    top_p = 0.8
    params = {'description': 'GalTransl 4B Q6_K · 日译简中'}

    @property
    def supported_src_list(self) -> list[str]:
        return ['日本語']

    @property
    def supported_tgt_list(self) -> list[str]:
        return ['简体中文']

    def _prompt(self, lines: list[str], terms: str, history: History) -> str:
        system = '你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，不要擅自添加原文中没有的特殊符号，也不要擅自增加或减少换行。'
        prefix = '历史翻译：' + '\n'.join(dst for _, dst in history) + '\n\n' if history else ''
        user = (prefix + '参考以下术语表（可为空，格式为src->dst #备注）：\n' + terms
                + '\n\n根据以上术语表的对应关系和备注，结合历史剧情和上下文，将下面的文本从日文翻译成简体中文：\n' + '\n'.join(lines))
        return _turn('system', system) + _turn('user', user) + '<|im_start|>assistant\n'
