"""Exercise the portable translation transports with temporary loopback servers."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from threading import Event, Thread
import unittest
from unittest.mock import patch

from ballontranslator.modules import llm_chat
from ballontranslator.modules.exceptions import LLMRequestStopped, LLMUserActionRequiredError
from ballontranslator.modules.translators import trans_local_novel as novel
from ballontranslator.modules.translators.trans_llm import LLMTranslator
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.llm_profiles import LLMProfile
from ballontranslator.utils.portable_models import LOCAL_OLLAMA_URL, QWEN_MODEL, QWEN_PROFILE


@contextmanager
def server(redirect: str = ''):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path, body))
            if redirect:
                self.send_response(307)
                self.send_header('Location', redirect)
                self.end_headers()
                return
            result = (
                {'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '译文'},
                              'finish_reason': 'stop'}], 'model': QWEN_MODEL}
                if self.path.startswith('/v1/') else
                {'done': True, 'done_reason': 'stop', 'response': '译文'}
            )
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, *_args) -> None:
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd:
        worker = Thread(target=httpd.serve_forever, kwargs={'poll_interval': 0.02})
        worker.start()
        try:
            yield f'http://127.0.0.1:{httpd.server_port}', seen
        finally:
            httpd.shutdown()
            worker.join()


class PortableRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, BT_PORTABLE_EDITOR='1'))
        self.qwen = LLMTranslator('日本語', '简体中文')
        self.profile = LLMProfile(id=QWEN_PROFILE, backend='openai', base_url=LOCAL_OLLAMA_URL + '/v1',
                                  require_api_key=False, model=QWEN_MODEL, model_options=[QWEN_MODEL])
        self.args = {'model': QWEN_MODEL, 'messages': [{'role': 'user', 'content': '原文'}]}

    def tearDown(self) -> None:
        if self.qwen.client is not None:
            self.qwen.client.close()

    def test_only_bundled_qwen_skips_rpm_and_fixed_delays(self) -> None:
        limits = {'proxy': '', 'max requests per minute': 1, 'delay': 0.3}
        with patch.object(self.qwen, 'get_param_value', side_effect=limits.__getitem__), \
                patch.object(self.qwen, '_initialize_client') as client, \
                patch.object(self.qwen, '_wait') as wait:
            for _ in range(2):
                self.qwen.request_chat_completion(self.profile, self.args)
            wait.assert_not_called()
            self.assertEqual(self.qwen.delay(), 0.0)
            self.assertEqual(client.return_value.chat.completions.create.call_count, 2)

    def test_secondary_launcher_cannot_reactivate_a_saved_external_endpoint(self) -> None:
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='0', BT_CHAPTER_GLOSSARY='0', BT_STAGE_PAGES='',
                        OLLAMA_HOST='http://example.invalid'), \
                patch.object(self.profile, 'base_url', 'https://example.invalid/v1'), \
                patch.object(self.qwen, '_initialize_client') as client, patch('requests.Session.post') as post:
            with self.assertRaises(LLMUserActionRequiredError):
                self.qwen.request_chat_completion(self.profile, self.args)
            for cls in (novel.LocalSakura, novel.LocalGalTransl):
                with self.subTest(cls=cls), self.assertRaises(LLMUserActionRequiredError):
                    cls('日本語', '简体中文').translate('原文')
            client.assert_not_called()
            post.assert_not_called()

    def test_unsafe_profile_model_or_proxy_stops_before_client(self) -> None:
        with patch.object(self.qwen, '_initialize_client') as initialize:
            for field, value in (
                ('id', 'codex'), ('backend', 'codex'), ('model', 'other:cloud'),
                ('base_url', ''), ('base_url', 'https://example.invalid/v1'),
                ('base_url', LOCAL_OLLAMA_URL + '@example.invalid/v1'),
                ('base_url', 'http://127.0.0.1:11434/v1'),
                ('base_url', LOCAL_OLLAMA_URL + '/other/v1'),
            ):
                with self.subTest(field=field, value=value), patch.object(self.profile, field, value), \
                        self.assertRaises(LLMUserActionRequiredError):
                    self.qwen.request_chat_completion(self.profile, self.args)
            for override in ({'model': 'other:cloud'}, {'extra_body': {'model': 'other:cloud'}}):
                with self.subTest(override=override), self.assertRaises(LLMUserActionRequiredError):
                    self.qwen.request_chat_completion(self.profile, {**self.args, **override})
            with patch.object(self.qwen, 'get_param_value', return_value='http://example.invalid'), \
                    self.assertRaisesRegex(LLMUserActionRequiredError, '代理'):
                self.qwen.request_chat_completion(self.profile, self.args)
            initialize.assert_not_called()

    def test_missing_selection_cannot_fall_back_or_trigger_codex_login(self) -> None:
        with patch.object(pcfg.module, 'llm_profiles', [self.profile]), \
                patch.dict(sys.modules, {'ballontranslator.modules.codex': None}), \
                patch.object(self.qwen, '_initialize_client') as initialize:
            for key in ('missing', 'codex'):
                with self.subTest(key=key), patch.object(pcfg.module, 'translator_llm_id', key), \
                        self.assertRaisesRegex(LLMUserActionRequiredError, 'local-manga'):
                    self.qwen.translate(['原文'])
            with patch.object(pcfg.module, 'llm_profiles', [LLMProfile(id='codex', backend='codex')]), \
                    patch.object(pcfg.module, 'translator_llm_id', QWEN_PROFILE), \
                    self.assertRaisesRegex(LLMUserActionRequiredError, 'local-manga'):
                self.qwen.translate(['原文'])
            initialize.assert_not_called()

    def test_local_novel_requests_reject_nonportable_endpoints(self) -> None:
        with patch.dict(os.environ, OLLAMA_HOST='127.0.0.1:11434'), patch('requests.Session.post') as post:
            for cls in (novel.LocalSakura, novel.LocalGalTransl):
                with self.subTest(cls=cls), self.assertRaisesRegex(LLMUserActionRequiredError, 'Ollama'):
                    cls('日本語', '简体中文').translate('原文')
            post.assert_not_called()

    @contextmanager
    def endpoints(self, origin: str, proxy: str):
        with patch.object(llm_chat, 'LOCAL_OLLAMA_URL', origin), \
                patch.object(novel, 'LOCAL_OLLAMA_URL', origin), \
                patch.object(self.profile, 'base_url', origin + '/v1'), \
                patch.dict(os.environ, OLLAMA_HOST=origin, HTTP_PROXY=proxy, NO_PROXY='', no_proxy=''):
            yield

    def test_all_three_models_use_only_the_bundled_service(self) -> None:
        with server() as (origin, seen), server() as (proxy, relayed), self.endpoints(origin, proxy):
            with patch.object(self.profile, 'api_key', 'saved-secret'):
                self.assertEqual(self.qwen.request_chat_completion(self.profile, self.args).content, '译文')
                self.assertEqual(self.qwen.client.api_key, self.qwen.dummy_api_key)
            for cls in (novel.LocalSakura, novel.LocalGalTransl):
                self.assertEqual(cls('日本語', '简体中文').translate('原文'), '译文')
        self.assertEqual([(path, body['model']) for path, body in seen], [
            ('/v1/chat/completions', QWEN_MODEL), ('/api/generate', novel.LocalSakura.model),
            ('/api/generate', novel.LocalGalTransl.model),
        ])
        self.assertEqual(relayed, [])

    def test_repeated_qwen_requests_without_remote_services(self) -> None:
        unavailable = {f'ballontranslator.modules.{name}': None for name in (
            'codex', 'openai_responses', 'responses_ws', 'llm_image', 'image_generation',
        )}
        with server() as (origin, seen), self.endpoints(origin, ''), patch.dict(sys.modules, unavailable):
            for _ in range(2):
                response = self.qwen.request_chat_completion(self.profile, self.args)
                self.assertEqual((response.content, response.finish_reason), ('译文', 'stop'))
        self.assertEqual(seen, [('/v1/chat/completions', self.args)] * 2)

    def test_mislabelled_local_profile_stops_before_starting_a_remote_turn(self) -> None:
        with patch.object(self.profile, 'backend', 'codex'), patch.object(pcfg.module, 'llm_profiles', [self.profile]), \
                patch.object(pcfg.module, 'translator_llm_id', QWEN_PROFILE), \
                patch.dict(sys.modules, {'ballontranslator.modules.codex': None}), \
                self.assertRaisesRegex(LLMUserActionRequiredError, 'local-manga'):
            self.qwen.translate(['原文'])

    def test_portable_cancellation_during_setup_or_response_rejects_stale_text(self) -> None:
        with patch.object(self.qwen, '_initialize_client') as initialize:
            client = initialize.return_value
            send = client.chat.completions.create
            self.qwen.set_stop_event(Event())
            initialize.side_effect = lambda _: self.qwen.set_stop_event(Event()) or client
            with self.assertRaises(LLMRequestStopped):
                self.qwen.request_chat_completion(self.profile, self.args)
            send.assert_not_called()
            initialize.side_effect = None
            send.side_effect = lambda **_: self.qwen.stop_event.set()
            with self.assertRaises(LLMRequestStopped):
                self.qwen.request_chat_completion(self.profile, self.args)
            send.assert_called_once_with(**self.args)

    def test_redirect_cannot_forward_dialogue(self) -> None:
        with server() as (other, forwarded), server(other + '/next') as (origin, attempts), \
                self.endpoints(origin, other):
            with self.assertRaises(llm_chat.LLMChatRequestError):
                self.qwen.request_chat_completion(self.profile, self.args)
            for cls in (novel.LocalSakura, novel.LocalGalTransl):
                with self.assertRaisesRegex(LLMUserActionRequiredError, '重定向'):
                    cls('日本語', '简体中文').translate('原文')
        self.assertEqual(len(attempts), 3)
        self.assertEqual(forwarded, [])
