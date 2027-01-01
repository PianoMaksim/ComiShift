import json
import os
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballontranslator.utils import config, network_mirrors


class ConfigRecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'config.json'
        styles = self.path.parent / 'styles'
        styles.mkdir()
        (styles / 'default.json').write_text('[]', encoding='utf8')
        for owner, name, replacement in (
            (config.shared, 'CONFIG_PATH', str(self.path)),
            (config.shared, 'DEFAULT_TEXTSTYLE_DIR', str(styles)),
            (config, 'pcfg', config.ProgramConfig()),
            (config, 'text_styles', []),
            (config, '_protected_config', None),
        ):
            guard = patch.object(owner, name, replacement)
            guard.start()
            self.addCleanup(guard.stop)

    def backups(self):
        return list(self.path.parent.glob('config.json.损坏-*'))

    def test_damaged_file_backed_up_byte_for_byte_before_saving(self):
        for raw in (b'{"cut":', b'\xff\xfe', b'[]'):
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                old = set(self.backups())
                notice = config.load_config()
                backup, = set(self.backups()) - old
                self.assertIn(str(backup), notice)
                self.assertEqual(self.path.read_bytes(), raw)
                self.assertEqual(backup.read_bytes(), raw)
                self.assertTrue(config.save_config())
                self.assertIsInstance(json.loads(self.path.read_bytes()), dict)

    def test_missing_or_valid_settings_need_no_backup(self):
        self.assertIsNone(config.load_config())
        self.assertTrue(config.save_config())
        self.path.write_text('{"darkmode": true}', encoding='utf-8-sig')
        self.assertIsNone(config.load_config())
        self.assertTrue(config.pcfg.darkmode)
        self.assertEqual(self.backups(), [])

    def test_bad_section_preserves_usable_settings_and_original_bytes(self):
        raw = b'{"package_manager": [], "text_styles_path": null, "darkmode": true}'
        self.path.write_bytes(raw)
        self.assertIn('package_manager', config.load_config())
        self.assertTrue(config.pcfg.darkmode)
        self.assertIsInstance(config.pcfg.package_manager, config.PackageManagerConfig)
        self.assertEqual(self.backups()[0].read_bytes(), raw)
        self.assertTrue(config.save_config())
        self.assertTrue(config.ProgramConfig.load(self.path).darkmode)

    def test_read_failure_disables_writing_until_reload(self):
        raw = b'{"darkmode": true}'
        self.path.write_bytes(raw)
        with patch.object(Path, 'read_bytes', side_effect=PermissionError('read denied')):
            self.assertIn('暂停写入', config.load_config())
        self.assertFalse(config.save_config())
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(self.backups(), [])
        self.assertIsNone(config.load_config())
        self.assertTrue(config.pcfg.darkmode)
        self.assertTrue(config.save_config())

    def test_backup_failure_prevents_close_or_chapter_save_and_leaves_no_partial_copy(self):
        raw = b'{"cut":'
        self.path.write_bytes(raw)
        with patch.object(config.os, 'fsync', side_effect=OSError('disk full')):
            self.assertIn('备份失败', config.load_config())
        self.assertFalse(config.save_config())
        self.assertFalse(config.save_config())
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(self.backups(), [])

    def test_externally_repaired_config_survives_save(self):
        self.path.write_bytes(b'{broken')
        config.load_config()
        restored = b'{"darkmode":true}'
        self.path.write_bytes(restored)
        self.assertFalse(config.save_config())
        self.assertEqual(self.path.read_bytes(), restored)
        self.assertEqual(self.backups()[0].read_bytes(), b'{broken')
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_failed_replace_leaves_original_and_can_retry(self):
        raw = b'{broken'
        self.path.write_bytes(raw)
        config.load_config()
        with patch.object(config.os, 'replace', side_effect=PermissionError('read-only')):
            self.assertFalse(config.save_config())
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])
        self.assertTrue(config.save_config())
        self.assertEqual(self.backups()[0].read_bytes(), raw)

    def test_first_run_mirrors_do_not_overwrite_existing_config(self):
        self.assertTrue(network_mirrors.write_raw_mirror_config(str(self.path), None, None))
        raw = b'{cut'
        self.path.write_bytes(raw)
        self.assertFalse(network_mirrors.write_raw_mirror_config(str(self.path), None, None))
        self.assertEqual(self.path.read_bytes(), raw)

    def test_portable_recovery_uses_local_translation_without_changing_a_healthy_choice(self):
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'):
            for broken in (b'[]', b'{"module": []}'):
                self.path.write_bytes(broken)
                self.assertIn('本机 Sakura', config.load_config())
                self.assertEqual(config.pcfg.module.translator, 'LocalSakura')
            self.path.write_bytes(b'{"module": {"translator": "LocalGalTransl"}}')
            self.assertIsNone(config.load_config())
            self.assertEqual(config.pcfg.module.translator, 'LocalGalTransl')

    def test_headless_broken_or_missing_stage_exits_before_model_initialization(self):
        from ballontranslator import launch
        from ballontranslator.utils import core_requirements, logger

        args = launch.parser.parse_args(['--headless', '--config', str(self.path)])
        with ExitStack() as guard:
            guard.enter_context(patch.dict(os.environ, BT_STAGE_PAGES='pages.json'))
            guard.enter_context(patch.object(launch, 'args', args))
            for owner, name in ((launch.os, 'chdir'), (launch, 'preload_msvc_runtime'),
                                (launch, 'ensure_resource_theme_files'), (logger, 'setup_logging'),
                                (config.shared, 'load_cache')):
                guard.enter_context(patch.object(owner, name))
            guard.enter_context(patch.object(core_requirements, 'ensure_core_requirements', return_value=False))
            for name in ('args', 'DEFAULT_DISPLAY_LANG', 'HEADLESS'):
                guard.enter_context(patch.object(config.shared, name, getattr(config.shared, name, None), create=True))
            for raw in (None, b'{broken', b'{}'):
                with self.subTest(raw=raw):
                    if raw is not None:
                        self.path.write_bytes(raw)
                    with self.assertRaisesRegex(SystemExit, '无界面任务已停止'):
                        launch.main()
                    if raw is None:
                        self.assertFalse(self.path.exists())
                    else:
                        self.assertEqual(self.path.read_bytes(), raw)

    def test_render_only_stage_remains_valid(self):
        self.path.write_text(json.dumps({'module': {
            'enable_detect': False, 'enable_ocr': False,
            'enable_translate': False, 'enable_inpaint': False,
        }}), encoding='utf8')
        self.assertIsNone(config.load_config(stage=True))
        self.assertTrue(config.pcfg.module.all_stages_disabled())
