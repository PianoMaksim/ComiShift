import copy
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx
import numpy as np

from ballontranslator.modules.exceptions import (
    LLMModelRequiredError,
    LLMUserActionRequiredError,
)
from ballontranslator.modules.context.errors import ContextLengthError
from ballontranslator.modules.context.token_usage import format_token_usage
from ballontranslator.modules.llm_chat import LLMChatRequestError
from ballontranslator.modules.translators.llm_translation_contract import (
    TranslationPromptSpec,
    InvalidNumTranslations,
    translation_system_prompt,
)
from ballontranslator.modules.translators.trans_llm import LLMTranslator
from ballontranslator.utils.config import LLMTranslateContext, pcfg
from ballontranslator.utils.llm_profiles import default_profile
from ballontranslator.utils.portable_models import LOCAL_OLLAMA_URL, QWEN_MODEL, QWEN_PROFILE
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class FakeStatusError(Exception):
    def __init__(self, message='provider says no', status_code=400, code=''):
        self.status_code = status_code
        self.code = code
        self.response = SimpleNamespace(
            json=lambda: {'error': {'message': message, 'code': code}},
            text='raw',
            status_code=status_code,
        )
        super().__init__('status')


class LLMTranslatorTest(unittest.TestCase):
    def setUp(self):
        self.translator = LLMTranslator('日本語', '简体中文')

    def test_cache_diagnostics_reach_logs_without_changing_local_requests(self) -> None:
        profile = default_profile('OpenAI')
        profile.id, profile.base_url = QWEN_PROFILE, LOCAL_OLLAMA_URL + '/v1'
        profile.model, profile.model_options = QWEN_MODEL, [QWEN_MODEL]
        responses = [
            {'type': 'cache_miss', 'reason': 'input_changed',
             'comparison_reusable_tokens': 2048, 'cache_missed_tokens': 1024,
             'input': 'private-source', 'access_token': 'private-token'},
            None,
            {'type': 'private\nAuthorization: secret', 'reason': {'input': 'private-source'},
             'comparison_reusable_tokens': True, 'cache_missed_tokens': -1},
        ]
        received = []

        def respond(request: httpx.Request) -> httpx.Response:
            diagnostics = responses[len(received)]
            received.append(json.loads(request.content))
            body = {'choices': [{'index': 0, 'finish_reason': 'stop',
                                'message': {'role': 'assistant', 'content': 'translated'}}],
                    'usage': {'prompt_tokens': 2500, 'completion_tokens': 10, 'total_tokens': 2510}}
            if diagnostics is not None:
                body['prompt_cache_diagnostics'] = diagnostics
            return httpx.Response(200, json=body)

        with httpx.Client(transport=httpx.MockTransport(respond)) as client, \
                mock.patch.object(self.translator, '_http_client', return_value=client), \
                mock.patch.object(self.translator.logger, 'debug') as debug:
            for attempt in range(1, 4):
                self.assertEqual(self.translator._request_translation(
                    profile, [{'role': 'system', 'content': 'rules'},
                              {'role': 'user', 'content': 'source'}],
                    usage_page_key='001.png', usage_attempt=attempt,
                ), 'translated')
        self.assertEqual(len(received), 3)
        self.assertTrue(all(body == received[0] for body in received))
        self.assertNotIn('comparison_response_id', json.dumps(received))
        lines = [call.args[0] for call in debug.call_args_list if call.args[0].startswith('LLM token usage:')]
        self.assertEqual(len(lines), 3)
        self.assertIn('page=001.png, attempt=1', lines[0])
        self.assertIn('"type":"cache_miss","reason":"input_changed"', lines[0])
        self.assertIn('"comparison_reusable_tokens":2048,"cache_missed_tokens":1024', lines[0])
        self.assertIn('prompt_cache_diagnostics=not_reported', lines[1])
        self.assertIn('prompt_cache_diagnostics=unrecognized', lines[2])
        self.assertNotIn('private', '\n'.join(lines))
        self.assertNotIn('secret', '\n'.join(lines))

    def test_local_page_contract_history_and_failure_rollback_through_sdk(self) -> None:
        for strict in (True, False):
            with self.subTest(strict=strict):
                profile = default_profile('OpenAI')
                profile.id, profile.base_url = QWEN_PROFILE, LOCAL_OLLAMA_URL + '/v1'
                profile.model, profile.model_options = QWEN_MODEL, [QWEN_MODEL]
                profile.json_schema_response_format = strict
                project = ProjImgTrans()
                project.pages = {str(page): [TextBlock(text=[f'source-{page}-{i}'])
                                            for i in range(count)]
                                 for page, count in enumerate((1, 3, 2, 1))}
                project._pagename2idx = {key: index for index, key in enumerate(project.pages)}
                project._image_info = {page: {'finish_code': 0} for page in project.pages}
                project.read_img = mock.Mock(return_value=np.zeros((16, 16, 3), dtype=np.uint8))
                received = []

                def respond(request: httpx.Request) -> httpx.Response:
                    body = json.loads(request.content)
                    received.append(body)
                    page = str(len(received) - 1)
                    content = {'translations': [{'id': i + 1, 'translation': f'target-{page}-{i}'}
                                                for i in range(len(project.pages[page]))]}
                    if page == '3':
                        content['translations'].append(content['translations'][0])
                    return httpx.Response(200, json={'choices': [{
                        'index': 0, 'finish_reason': 'stop',
                        'message': {'role': 'assistant', 'content': json.dumps(content)},
                    }]})

                settings = {'llm_profiles': [profile], 'translator_llm_id': profile.id,
                            'llm_translate_context': LLMTranslateContext.HISTORY,
                            'llm_prior_context_token_budget': 4096, 'llm_translate_vision': True,
                            'llm_translate_summary_memory': False, 'llm_glossary_path': ''}
                with mock.patch.object(LLMTranslator, 'params', copy.deepcopy(LLMTranslator.params)), \
                        mock.patch.dict(pcfg.module.__dict__, settings), \
                        httpx.Client(transport=httpx.MockTransport(respond)) as client:
                    translator = LLMTranslator('日本語', 'English')
                    translator.set_param_value('retry attempts', 1)
                    with mock.patch.object(translator, '_http_client', return_value=client):
                        for page in ('0', '1', '2'):
                            translator.translate_textblk_lst(project.pages[page], project=project,
                                                             page_key=page, full_page=True)
                            project.mark_translation_finished(page, 'English')
                            self.assertEqual(project.pages[page][0].translation, f'target-{page}-0')
                        window = translator._history_window
                        with self.assertRaises(InvalidNumTranslations):
                            translator.translate_textblk_lst(project.pages['3'], project=project,
                                                             page_key='3', full_page=True)
                        self.assertIs(translator._history_window, window)
                        self.assertEqual(project.pages['3'][0].translation, '')
                self.assertEqual(len(received), 4)
                for n, body in enumerate(received):
                    if strict:
                        keys = [str(i + 1) for i in range(len(project.pages[str(n)]))]
                        self.assertEqual(body['response_format']['json_schema']['schema']['required'], keys)
                    else:
                        self.assertEqual(body['response_format'], {'type': 'json_object'})
                    self.assertEqual(body['model'], QWEN_MODEL)
                    self.assertNotIn('extra_body', body)
                    self.assertEqual(body['messages'][-1]['content'][-1]['type'], 'image_url')
                    self.assertNotIn('prompt_cache_options', body)
                    self.assertIsInstance(body['messages'][0]['content'], str)
                history_content = received[2]['messages'][-2]['content']
                self.assertEqual(received[2]['messages'][-2]['role'], 'assistant')
                history = json.loads(history_content)
                self.assertEqual(history, {str(i + 1): f'target-1-{i}' for i in range(3)})
                for previous, current in zip(received[1:], received[2:]):
                    prefix = previous['messages'][:-1]
                    self.assertEqual(prefix, current['messages'][:len(prefix)])

    def _prompt_spec(
        self,
        profile,
        *,
        summary_enabled: bool = False,
    ) -> TranslationPromptSpec:
        target_language = self.translator._translated_lang(
            self.translator.lang_target
        )
        return TranslationPromptSpec(
            source_language=self.translator._translated_lang(
                self.translator.lang_source
            ),
            target_language=target_language,
            system_prompt=translation_system_prompt(
                profile.prompt,
                target_language,
                history_enabled=False,
                summary_enabled=summary_enabled,
            ),
            summary_enabled=summary_enabled,
        )

    def test_text_disabled_profile_is_not_translator_usable(self):
        old_profiles = pcfg.module.llm_profiles
        old_translator_llm_id = pcfg.module.translator_llm_id
        profile = default_profile('OpenAI')
        profile.support_text = False
        try:
            pcfg.module.llm_profiles = [profile]
            pcfg.module.translator_llm_id = profile.id

            with self.assertRaisesRegex(RuntimeError, 'text translation'):
                _ = self.translator.profile
        finally:
            pcfg.module.llm_profiles = old_profiles
            pcfg.module.translator_llm_id = old_translator_llm_id

    def test_text_enabled_profile_requires_model(self) -> None:
        old_profiles = pcfg.module.llm_profiles
        old_translator_llm_id = pcfg.module.translator_llm_id
        try:
            for profile in (default_profile('OpenAI'), default_profile('LM Studio')):
                with self.subTest(backend=profile.backend):
                    profile.model = ''
                    pcfg.module.llm_profiles = [profile]
                    pcfg.module.translator_llm_id = profile.id

                    with self.assertRaises(LLMModelRequiredError):
                        _ = self.translator.profile
                    with self.assertRaises(LLMModelRequiredError):
                        self.translator._api_args(profile, [{'role': 'user', 'content': 'x'}])

                    profile.model = 'stale-model'
                    profile.model_options = []
                    with self.assertRaises(LLMModelRequiredError):
                        _ = self.translator.profile
                    with self.assertRaises(LLMModelRequiredError):
                        self.translator._api_args(profile, [{'role': 'user', 'content': 'x'}])
        finally:
            pcfg.module.llm_profiles = old_profiles
            pcfg.module.translator_llm_id = old_translator_llm_id

    def test_run_diagnostics_only_report_applicable_output_limit(self) -> None:
        for profile in (default_profile('OpenAI'), default_profile('LM Studio')):
            with self.subTest(backend=profile.backend):
                profile.model = 'selected-model'
                profile.model_options = ['selected-model']
                profile.max_tokens = 1234
                with mock.patch.object(pcfg.module, 'llm_profiles', [profile]), \
                        mock.patch.object(pcfg.module, 'translator_llm_id', profile.id):
                    description = self.translator.translation_run_description()
                self.assertIn('max_output_tokens=1234', description)
                self.assertIn(f'model={profile.model!r}', description)
                self.assertIn('thinking_setting=', description)

    def test_legacy_provider_keeps_page_id_schema_and_message_content(self):
        profile = default_profile('LM Studio')
        messages = [{'role': 'system', 'content': 'stable prefix'}]

        one_item = self.translator._api_args(
            profile,
            messages,
            expected_translations=1,
        )
        three_items = self.translator._api_args(
            profile,
            messages,
            expected_translations=3,
        )

        self.assertIs(one_item['messages'], messages)
        self.assertIs(three_items['messages'], messages)
        self.assertEqual(
            one_item['response_format']['json_schema']['schema']['required'],
            ['1'],
        )
        self.assertEqual(
            three_items['response_format']['json_schema']['schema']['required'],
            ['1', '2', '3'],
        )

    def test_translate_passes_input_count_to_structured_request(self):
        profile = default_profile('LM Studio')
        with mock.patch.object(
            self.translator,
            '_request_translation',
            return_value='{"1":"甲","2":"乙","3":"丙"}',
        ) as request:
            result = self.translator._translate(
                ['a', 'b', 'c'],
                profile=profile,
                prompt_spec=self._prompt_spec(profile),
            )

        self.assertEqual(result, ['甲', '乙', '丙'])
        self.assertEqual(request.call_args.kwargs['expected_translations'], 3)

    def test_context_status_error_is_typed_and_preserves_provider_message(self):
        provider_message = (
            "This model's maximum context length is 4096 tokens, but the "
            'request used 5000 tokens.'
        )
        provider_error = FakeStatusError(provider_message)
        profile = default_profile('OpenAI')

        with mock.patch.object(
            self.translator,
            'request_chat_completion',
            side_effect=LLMChatRequestError(provider_error),
        ), self.assertRaisesRegex(
            ContextLengthError, 'maximum context length'
        ) as caught:
            self.translator._request_translation(
                profile, [{'role': 'user', 'content': 'x'}]
            )
        self.assertIs(caught.exception.__cause__, provider_error)

    def test_context_error_code_is_recognized_but_unrelated_errors_are_not(self):
        profile = default_profile('OpenAI')
        coded_error = FakeStatusError(
            'input rejected',
            code='context_length_exceeded',
        )
        with mock.patch.object(
            self.translator,
            'request_chat_completion',
            side_effect=LLMChatRequestError(coded_error),
        ), self.assertRaises(ContextLengthError):
            self.translator._request_translation(
                profile, [{'role': 'user', 'content': 'x'}]
            )

        unrelated_errors = (
            FakeStatusError('max_tokens must be less than 8192'),
            FakeStatusError('maximum context length exceeded', status_code=404),
            FakeStatusError('maximum context length exceeded', status_code=500),
            FakeStatusError('rate limit exceeded', status_code=429),
        )
        for error in unrelated_errors:
            with self.subTest(error=error.response.json()['error']['message']):
                with mock.patch.object(
                    self.translator,
                    'request_chat_completion',
                    side_effect=LLMChatRequestError(error),
                ), self.assertRaises(LLMChatRequestError) as caught:
                    self.translator._request_translation(
                        profile,
                        [{'role': 'user', 'content': 'x'}],
                    )
                self.assertNotIsInstance(caught.exception, ContextLengthError)

    def test_user_action_required_bypasses_ordinary_retries(self):
        profile = default_profile('OpenAI')
        self.translator.set_param_value('retry attempts', 5)
        self.translator.set_param_value('retry timeout', 0)

        with mock.patch.object(
            self.translator,
            '_request_translation',
            side_effect=LLMUserActionRequiredError('update the profile'),
        ) as request:
            with self.assertRaisesRegex(
                LLMUserActionRequiredError,
                'update the profile',
            ):
                self.translator._translate(
                    ['source'],
                    profile=profile,
                    prompt_spec=self._prompt_spec(profile),
                    page_key='003-0.png',
                )

        self.assertEqual(request.call_count, 1)

    def test_token_usage_supports_openai_and_deepseek_cache_fields(self):
        openai_usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=SimpleNamespace(cached_tokens=80),
        )
        deepseek_usage = {
            'prompt_tokens': 100,
            'completion_tokens': 20,
            'completion_tokens_details': {'reasoning_tokens': 18},
            'total_tokens': 120,
            'prompt_cache_hit_tokens': 70,
            'prompt_cache_miss_tokens': 30,
        }
        self.assertEqual(
            format_token_usage(openai_usage),
            'prompt=100, completion=20, total=120, cache_hit=80',
        )
        self.assertEqual(
            format_token_usage(deepseek_usage),
            'prompt=100, completion=20, reasoning=18, total=120, '
            'cache_hit=70, cache_miss=30',
        )

        class IncompleteUsage:
            total_tokens = 3

            @property
            def prompt_tokens(self):
                raise RuntimeError('not available')

        self.assertEqual(
            format_token_usage(IncompleteUsage()),
            'total=3',
        )
        self.assertEqual(format_token_usage(None), '')


    def test_joined_bubbles_translate_as_one_item_and_keep_block_order(self) -> None:
        with mock.patch.object(self.translator, '_request_translation',
                               return_value='{"1":["a1","a2"],"2":"b"}') as request:
            result = self.translator.translate(['A1', 'B', 'A2'], groups=[0, 1, 0])

        self.assertEqual(result, ['a1', 'b', 'a2'])
        self.assertEqual(request.call_args.kwargs['part_counts'], (2, 1))
        prompt = request.call_args.args[1][-1]['content']
        items = json.loads(prompt[prompt.index('['):])
        self.assertEqual(items, [{'id': 1, 'source': ['A1', 'A2']}, {'id': 2, 'source': 'B'}])

    def test_moved_line_is_retranslated_with_the_rest_of_the_page_as_context(self) -> None:
        sources = ['これは一体どういうことかな', 'まるで私が何日も', 'イカされた',
                   '少し乳首に触れるだけで', '媚薬を使って調教をした後みたいなおっぱいじゃないか']
        first = {'1': '这到底是怎么回事', '2': '就像我连续好几天', '3': '被下药调教了一样',
                 '4': '只要稍微触碰乳头', '5': '就不是那种胸部吗'}
        fixed = {'1': '就像我连续好几天', '2': '被弄到高潮了', '3': '只要稍微触碰乳头',
                 '4': '用媚药调教过之后的胸部一样嘛'}
        responses = [json.dumps(first, ensure_ascii=False), json.dumps(fixed, ensure_ascii=False)]
        with mock.patch.object(self.translator, '_request_translation', side_effect=responses) as request:
            result = self.translator.translate(list(sources))

        self.assertEqual(result, ['这到底是怎么回事', *fixed.values()])
        retry = request.call_args_list[1].args[1][-1]['content']
        context, current = retry.split('INPUT:')
        self.assertIn('CONTEXT', context)
        self.assertIn(sources[0], context)
        self.assertEqual([item['source'] for item in json.loads(current)], sources[1:])

    def test_recheck_that_does_not_help_keeps_the_first_result(self) -> None:
        sources = ['これは一体どういうことかな', 'まるで私が何日も', 'イカされた',
                   '少し乳首に触れるだけで', '媚薬を使って調教をした後みたいなおっぱいじゃないか']
        first = ['这到底是怎么回事', '就像我连续好几天', '被下药调教了一样', '只要稍微触碰乳头', '就不是那种胸部吗']
        same = json.dumps(dict(zip('1234', first[1:])), ensure_ascii=False)
        responses = [json.dumps(dict(zip('12345', first)), ensure_ascii=False), same]
        with mock.patch.object(self.translator, '_request_translation', side_effect=responses) as request:
            self.assertEqual(self.translator.translate(list(sources)), first)
        self.assertEqual(request.call_count, 2)


    def test_joined_bubble_part_left_with_punctuation_is_retranslated(self) -> None:
        sources = ['まるで私が何日も', 'イカされた！！', '媚薬を使って調教をした後みたいなおっぱいじゃないか']
        responses = ['{"1":["，","简直就像我几天前服用媚药被调教后的胸部一样"],"2":"中招了！！"}',
                     '{"1":["简直就像我连续好几天","用媚药调教过之后的胸部嘛"],"2":"被弄到高潮了！！"}']
        with mock.patch.object(self.translator, '_request_translation', side_effect=responses) as request:
            result = self.translator.translate(list(sources), groups=[0, 1, 0])

        self.assertEqual(result, ['简直就像我连续好几天', '被弄到高潮了！！', '用媚药调教过之后的胸部嘛'])
        self.assertEqual(request.call_count, 2)


if __name__ == '__main__':
    unittest.main()
