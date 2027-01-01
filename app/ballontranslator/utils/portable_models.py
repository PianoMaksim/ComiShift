"""Portable model choices, offline policy and private Ollama lifecycle."""
import json
import os
import threading
import time
from http.client import HTTPException
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


MODEL_CHOICES = {
    "LLMTranslator": "Qwen3.5-4B · Q4_K_M",
    "LocalSakura": "Sakura 7B · IQ4_XS",
    "LocalGalTransl": "GalTransl 4B · Q6_K",
}
# The first choice in each group is the recovery default. A registry can
# contain more entries than the portable model files present on disk.
PORTABLE_MODULES = {
    'textdetector': ('koharu',),
    'ocr': ('manga_ocr',),
    'inpainter': ('lama_large_512px', 'opencv-tela'),
    'translator': ('LocalSakura', 'LLMTranslator', 'LocalGalTransl'),
}
QWEN_PROFILE = "local-manga"
QWEN_MODEL = "qwen3.5:4b-q4_K_M"
LOCAL_OLLAMA_URL = "http://127.0.0.1:18434"
# A headless translation worker stopped for a shared service/model failure, not a user pause.
TRANSLATION_BLOCKED_EXIT = 73
# Ollama answers an unload request at once, but a model that is still busy with
# a request stays loaded until that request ends (measured with the bundled
# 0.40.16: answered in 30 ms, listed for 26-33 s more). An idle model left the
# list within 0.2 s. The list is read again for this long before giving up.
RELEASE_CONFIRM_S = 5.0
RELEASE_POLL_S = 0.1


def is_ollama_repeat_limit(status: int, detail: object) -> bool:
    """Match the Ollama error itself, never echoed input or unrelated diagnostics.

    >>> is_ollama_repeat_limit(500, {'message': 'prediction aborted, token repeat limit reached'})
    True
    """
    if isinstance(detail, dict):
        detail = detail.get('message')
    return status == 500 and isinstance(detail, str) and 'token repeat limit reached' in detail.casefold()


def module_display_name(module_key: str) -> str:
    """Use the same short names in selectors and recovery notices.

    >>> module_display_name('LocalSakura')
    'Sakura 7B'
    >>> module_display_name('custom')
    'custom'
    """
    if module_key in MODEL_CHOICES:
        return MODEL_CHOICES[module_key].split(' · ', 1)[0]
    return {
        'koharu': 'Koharu Layout HighRes',
        'manga_ocr': 'Manga OCR',
        'lama_large_512px': 'LaMa 512',
        'opencv-tela': 'OpenCV',
    }.get(module_key, module_key)


def is_portable() -> bool:
    """Use the same offline policy in the editor and its chapter workers."""
    return (os.environ.get('BT_PORTABLE_EDITOR') == '1'
            or os.environ.get('BT_CHAPTER_GLOSSARY') == '1'
            or bool(os.environ.get('BT_STAGE_PAGES')))


def check_offline_socket(event: str, args: tuple) -> None:
    """Keep Python networking local in the portable editor and stage processes.

    >>> check_offline_socket('socket.connect', (None, ('127.0.0.1', 18434)))
    >>> check_offline_socket('socket.getaddrinfo', ('example.invalid', 443))
    Traceback (most recent call last):
    ...
    PermissionError: 便携版不允许访问外部网络。
    """
    if event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'):
        host = args[0]
    elif event in ('socket.connect', 'socket.sendto', 'socket.sendmsg', 'socket.getnameinfo'):
        address = args[0] if event == 'socket.getnameinfo' else args[-1]
        if not isinstance(address, tuple):
            return  # Local pipe or file socket.
        host = address[0]
    else:
        return
    if host not in (None, 'localhost', '127.0.0.1', '::1', b'localhost', b'127.0.0.1', b'::1'):
        raise PermissionError('便携版不允许访问外部网络。')


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs) -> None:
        return None


def release_ollama(*, deadline: float | None = None, stop: threading.Event | None = None) -> bool:
    """Ask the private Ollama server to unload and wait for an empty model list.

    The chapter queue shares one monotonic deadline across requests and retries.
    Same-page comparison keeps its short confirmation window. A refused
    connection means no server is running. An invalid reply proves nothing.

    >>> from unittest.mock import patch
    >>> with patch.dict(os.environ, BT_PORTABLE_EDITOR='1', OLLAMA_HOST='invalid'):
    ...     release_ollama()
    False
    """
    host = os.environ.get("OLLAMA_HOST", LOCAL_OLLAMA_URL).rstrip('/')
    if '://' not in host:
        host = 'http://' + host
    if is_portable() and host != LOCAL_OLLAMA_URL:
        return False
    opener = build_opener(ProxyHandler({}), _NoRedirect())

    def timeout(limit: float) -> float:
        if stop is not None and stop.is_set():
            raise TimeoutError
        if deadline is None:
            return limit
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return min(limit, remaining)

    def loaded_models() -> set[str]:
        with opener.open(host + "/api/ps", timeout=timeout(3)) as response:
            entries = json.load(response)["models"]
        if not isinstance(entries, list):
            raise ValueError("Invalid model list")
        models = {entry["model"] for entry in entries}
        if not all(isinstance(name, str) and name.strip() for name in models):
            raise ValueError("Invalid model name")
        return models

    try:
        asked = loaded_models()
        for model in asked:
            body = json.dumps({"model": model, "keep_alive": 0}).encode()
            request = Request(host + "/api/generate", body, {"Content-Type": "application/json"})
            opener.open(request, timeout=timeout(15)).close()
        # Acceptance can precede release by 30+ seconds. A different loaded model
        # also means the next stage cannot yet take over.
        if deadline is None:
            deadline = time.monotonic() + RELEASE_CONFIRM_S
        while asked and loaded_models():
            time.sleep(timeout(RELEASE_POLL_S))
    except URLError as error:
        # Nothing listens on the port: no server, so no memory to release.
        return isinstance(error.reason, ConnectionRefusedError)
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return False
    return True
