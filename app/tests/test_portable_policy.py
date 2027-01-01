"""Portable startup, local module selection and lifecycle guards."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ballontranslator import launch
from ballontranslator.modules import MODULETYPE_TO_REGISTRIES
from ballontranslator.utils import config, portable_models as policy
from ballontranslator.utils.registry import LazyModuleError


class PortablePolicyTests(unittest.TestCase):
    def test_registry_filters_both_menu_and_resolution_in_gui_and_workers(self) -> None:
        flags = dict(BT_PORTABLE_EDITOR='', BT_CHAPTER_GLOSSARY='', BT_STAGE_PAGES='')
        with patch.dict(os.environ, flags):
            full = {k: set(r.module_dict) for k, r in MODULETYPE_TO_REGISTRIES.items()}
            self.assertEqual(full, {k: set(v) for k, v in policy.PORTABLE_MODULES.items()})
            # Simulate a third-party plugin so filtering is tested even in a clean install.
            for registry in MODULETYPE_TO_REGISTRIES.values():
                self.enterContext(patch.dict(registry.module_dict, {'external': object}))
            for mode in flags:
                with self.subTest(mode=mode), patch.dict(os.environ, {mode: '1'}):
                    for kind, registry in MODULETYPE_TO_REGISTRIES.items():
                        allowed = set(policy.PORTABLE_MODULES[kind])
                        self.assertEqual(set(registry.module_dict), allowed)
                        for key in allowed:
                            self.assertIsNotNone(registry.get_spec(key), key)
                        self.assertIsNone(registry.get('external'))
                        with self.assertRaisesRegex(LazyModuleError, '便携版'):
                            registry.resolve_module('external')
            for kind, registry in MODULETYPE_TO_REGISTRIES.items():
                self.assertEqual(set(registry.module_dict), full[kind] | {'external'})

    def test_standalone_custom_module_is_not_confused_with_a_retired_backend(self) -> None:
        cfg = config.ProgramConfig()
        cfg.module.ocr = 'custom'
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='', BT_CHAPTER_GLOSSARY='', BT_STAGE_PAGES=''), \
                patch.dict(MODULETYPE_TO_REGISTRIES['ocr'].module_dict, {'custom': object}):
            self.assertEqual(config._portable_choices(cfg), '')
            self.assertEqual(cfg.module.ocr, 'custom')
            with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'):
                self.assertIn('Manga OCR', config._portable_choices(cfg))
                self.assertEqual(cfg.module.ocr, 'manga_ocr')

    def test_old_cloud_settings_do_not_become_active_or_erase_saved_profiles(self) -> None:
        cfg = config.ProgramConfig()
        m = cfg.module
        m.translator = 'google'
        cfg.drawpanel.inpainter = 'remote'
        original = list(m.llm_profiles)
        self.assertIn('Sakura', config._portable_choices(cfg))
        self.assertEqual(m.translator, 'LocalSakura')
        self.assertEqual(cfg.drawpanel.inpainter, 'lama_large_512px')
        self.assertEqual(m.llm_profiles[:len(original)], original)
        qwen = config.profile_by_id(m.llm_profiles, policy.QWEN_PROFILE)
        self.assertEqual(qwen.base_url, policy.LOCAL_OLLAMA_URL + '/v1')
        self.assertEqual(qwen.model, policy.QWEN_MODEL)
        self.assertFalse(qwen.require_api_key)
        m.translator, m.translator_llm_id = 'LLMTranslator', 'codex'
        self.assertIn('Qwen', config._portable_choices(cfg))
        self.assertEqual(m.translator_llm_id, policy.QWEN_PROFILE)
        for key in policy.MODEL_CHOICES:
            m.translator = key
            self.assertFalse(config._portable_choices(cfg))
            self.assertEqual(m.translator, key)
        self.assertEqual(sum(p.id == policy.QWEN_PROFILE for p in m.llm_profiles), 1)

    def test_recovery_notices_use_menu_labels_without_changing_saved_keys(self) -> None:
        cfg = config.ProgramConfig()
        for name in policy.PORTABLE_MODULES:
            setattr(cfg.module, name, 'old')
        cfg.drawpanel.inpainter = 'old'
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'):
            notice = config._portable_choices(cfg)
        for text in ('检测改为 Koharu Layout HighRes', '识别改为 Manga OCR', '修补改为 LaMa 512',
                     '翻译改为 Sakura 7B', '画笔改为 LaMa 512'):
            self.assertIn(text, notice)
        for name, choices in policy.PORTABLE_MODULES.items():
            self.assertEqual(getattr(cfg.module, name), choices[0])
        self.assertEqual(config._portable_choices(cfg), '')

    def test_replaced_modules_block_only_their_active_stage(self) -> None:
        for kind, switch in (('textdetector', 'enable_detect'), ('ocr', 'enable_ocr'),
                             ('translator', 'enable_translate'), ('inpainter', 'enable_inpaint')):
            for enabled in (True, False):
                with self.subTest(kind=kind, enabled=enabled):
                    cfg = config.ProgramConfig()
                    setattr(cfg.module, kind, 'retired')
                    setattr(cfg.module, switch, enabled)
                    self.assertEqual(bool(config._portable_choices(cfg, stage=True)), enabled)
                    self.assertEqual(getattr(cfg.module, kind), policy.PORTABLE_MODULES[kind][0])

    def test_no_portable_update_or_process_replacement_even_from_stale_signals(self) -> None:
        from ballontranslator.ui.mainwindow import MainWindow
        window = Mock()
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'), patch.object(launch, 'BT', window), \
                patch.object(os, 'execv') as replace, patch('qtpy.QtWidgets.QMessageBox.information') as info:
            MainWindow.check_for_updates(window)
            MainWindow.apply_confirmed_update(window, {}, 'old')
            self.assertFalse(window.update_thread.mock_calls)
            MainWindow.retranslateUI(window)
            window.save_config.assert_called_once_with()
            launch.restart()
            self.assertIn('重新打开', info.call_args.args[-1])
            window.close.assert_not_called()
            replace.assert_not_called()

    def test_only_an_existing_proxy_can_be_cleared_in_the_editor(self) -> None:
        from ballontranslator.ui import module_manager
        params = {'delay': 0.3, 'max requests per minute': 20, 'proxy': {'value': ''}, 'retry attempts': 5}
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'), \
                patch.object(module_manager.cfg_module, 'get_params', return_value={'LLMTranslator': params}):
            get = module_manager.ModuleManager.moduleParams
            self.assertEqual(get(None, 'translator', 'LLMTranslator'), {'retry attempts': 5})
            params['proxy']['value'] = 'http://example.invalid'
            self.assertIn('proxy', get(None, 'translator', 'LLMTranslator'))
            self.assertEqual((params['delay'], params['max requests per minute']), (0.3, 20))

    def test_only_local_addresses_for_socket_and_model_release(self) -> None:
        for host in ('localhost', '127.0.0.1', '::1', b'127.0.0.1'):
            policy.check_offline_socket('socket.getaddrinfo', (host, 18434))
            policy.check_offline_socket('socket.connect', (None, (host, 18434)))
        for event, args in (
            ('getaddrinfo', ('example.invalid', 443)), ('gethostbyname', ('example.invalid',)),
            ('gethostbyaddr', ('192.0.2.1',)), ('getnameinfo', (('192.0.2.1', 80),)),
            ('connect', (None, ('192.0.2.1', 443))), ('sendto', (None, ('192.0.2.1', 80))),
        ):
            with self.subTest(event=event), self.assertRaises(PermissionError):
                policy.check_offline_socket('socket.' + event, args)
        with patch.dict(os.environ, BT_CHAPTER_GLOSSARY='1', OLLAMA_HOST='127.0.0.1:11434'), \
                patch.object(policy, 'build_opener') as opener:
            self.assertFalse(policy.release_ollama())
            opener.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows portable launcher')
    def test_launcher_passes_one_portable_path_and_preserves_dropped_files(self) -> None:
        tools = Path(__file__).resolve().parents[2] / 'tools'
        with patch.object(sys, 'path', [str(tools), *sys.path]):
            import gui
            import portable
        paths = ['一章, 上', 'second folder']
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, PATH='inherited', TORCH_HOME='external'):
            root = Path(folder)
            python = root / 'app' / 'python' / 'python.exe'
            with patch.multiple(portable, ROOT=root, PYTHON=python, LOGS=root / 'logs', EVENT=None), \
                    patch.object(gui, 'LOGS', root / 'logs'), patch.object(sys, 'argv', ['gui.py', 'gui', *paths]), \
                    patch.object(portable.Session, 'editor', autospec=True) as editor:
                gui.main()
            env = editor.call_args.args[0].env
            self.assertEqual(env['PATH'].split(os.pathsep), [str(python.parent), str(python.parent / 'Scripts'), 'inherited'])
            self.assertEqual(env['TEMP'], str(root / 'cache' / 'tmp'))
            self.assertNotIn('TORCH_HOME', env)
            self.assertEqual(json.loads(env['BT_PORTABLE_INPUTS']), paths)
            self.assertEqual(env['OLLAMA_HOST'], '127.0.0.1:18434')

    @unittest.skipUnless(sys.platform == 'win32', 'Windows portable launcher')
    def test_redirect_does_not_count_as_ollama_readiness(self) -> None:
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2] / 'tools'), *sys.path]):
            import portable
        server = Mock()
        server.poll.side_effect = [None, None]
        with patch.object(portable, 'HTTPConnection') as connect, patch.object(portable.time, 'sleep'):
            conn = connect.return_value
            conn.getresponse.side_effect = [Mock(status=307), Mock(status=200)]
            portable.Session.wait_for_server(None, server)
            self.assertEqual(connect.call_count, 2)
            for call in connect.call_args_list:
                self.assertEqual(call.args, ('127.0.0.1', 18434))
            conn.request.assert_called_with('GET', '/api/version')
