"""Exercise portable dependency and update entry points without network or installers."""
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ballontranslator.utils import core_requirements, download_util, package_installer, updater
from ballontranslator.utils.py_package_manager import MissingModuleRequirements, PyPackageManager


class PortableDependencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, BT_PORTABLE_EDITOR='1'))

    def test_core_failure_reports_the_requirement_without_repair(self) -> None:
        with patch.object(core_requirements, 'check_core_requirements_file', return_value=['qtpy']), \
                patch.object(package_installer, 'install') as install:
            with self.assertRaisesRegex(RuntimeError, 'qtpy'):
                core_requirements.ensure_core_requirements()
            install.assert_not_called()

    def test_deps_and_direct_installer_refuse_before_torch_removal(self) -> None:
        with patch.object(PyPackageManager, '_prepare_install_requests') as plan, \
                patch.object(package_installer, 'build_install_command') as command, \
                patch('subprocess.run') as remove:
            for result in (PyPackageManager().install(['torch']), package_installer.install(['torch'])):
                self.assertFalse(result.ok)
                self.assertIn('torch', result.error)
            plan.assert_not_called()
            command.assert_not_called()
            remove.assert_not_called()

    def test_missing_packages_stop_batch_and_standalone_preparation(self) -> None:
        from ballontranslator.ui import module_manager as mm
        manager = Mock(spec=mm.ModuleManager)
        manager._missing_modules_text = mm.ModuleManager._missing_modules_text
        thread = SimpleNamespace(last_missing_requirements=['torch'], last_set_module_name='manga_ocr')
        finished, failed = Mock(), Mock()
        with patch.object(mm.pcfg.package_manager, 'auto_install_missing_packages', True), \
                patch.object(mm, 'create_error_dialog') as error, \
                patch.object(mm, 'confirm_torch_install_device') as select_torch:
            mm.ModuleManager.reinstallTorch(manager)
            mm.ModuleManager._handle_batch_missing_packages(
                manager, [], [MissingModuleRequirements('ocr', 'manga_ocr', ['torch'])], finished, failed,
            )
            self.assertFalse(mm.ModuleManager._handle_missing_packages(manager, thread))
            self.assertIn('manga_ocr', str(error.call_args.args[0]))
            self.assertIn('torch', str(thread.last_error))
            failed.assert_called_once()
            finished.assert_not_called()
            select_torch.assert_not_called()
            manager._install_missing_packages_and_retry.assert_not_called()
            manager._install_batch_missing_packages.assert_not_called()

    def test_archive_and_single_file_checks_only_use_local_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(download_util.shared, 'cache_data', {}), \
                patch.object(download_util.shared, 'check_local_file_hash', True), \
                patch.object(download_util.shared, 'CACHE_UPDATED', False), \
                patch.object(download_util, 'try_download_files') as fetch:
            path = Path(tmp, 'weights.bin')
            wanted = sha256(b'good').hexdigest()
            for archive in (None, 'weights.zip'):
                with self.subTest(archive=archive):
                    args = dict(url='https://example.invalid', files=path.name, save_dir=tmp,
                                archived_files=archive, sha256_pre_calculated=wanted)
                    path.unlink(missing_ok=True)
                    download_util.shared.cache_data.clear()
                    with self.assertRaisesRegex(FileNotFoundError, 'weights.bin'):
                        download_util.download_and_check_files(**args)
                    path.write_bytes(b'bad')
                    with self.assertRaisesRegex(ValueError, 'weights.bin'):
                        download_util.download_and_check_files(**args)
                    self.assertEqual(path.read_bytes(), b'bad')
                    path.write_bytes(b'good')
                    self.assertTrue(download_util.download_and_check_files(**args))
            fetch.assert_not_called()

    def test_missing_chinese_dictionary_warns_once_and_preserves_text(self) -> None:
        from ballontranslator.utils import text_processing as tp
        with patch.object(tp, 'CHSEG', None), \
                patch('ballontranslator.modules.prepare_local_files.prepare_pkuseg',
                      side_effect=FileNotFoundError('features.pkl')) as prepare, \
                patch('ballontranslator.utils.message.create_info_dialog') as warn:
            for line in ('中文测试', '保留 空格…'):
                words, delimiter = tp.seg_text(line, '简体中文')
                self.assertEqual(delimiter.join(words), line)
                self.assertEqual(words, list(line))
            prepare.assert_called_once()
            warn.assert_called_once()
            self.assertIn('features.pkl', warn.call_args.args[0])

    def test_direct_downloads_and_updater_cannot_start(self) -> None:
        with patch.object(download_util, 'urlopen') as get, \
                patch.object(download_util.requests, 'Session') as session, \
                patch.object(updater, 'urlopen') as check:
            with self.assertRaisesRegex(FileNotFoundError, 'font.ckpt'):
                download_util.download_url_to_file('https://example.invalid', 'font.ckpt')
            with self.assertRaisesRegex(FileNotFoundError, 'file.bin'):
                download_util.download_file_from_google_drive('id', 'file.bin')
            with self.assertRaisesRegex(RuntimeError, '便携版'):
                updater.BallonsTranslatorUpdater().check_and_update()
            get.assert_not_called()
            session.assert_not_called()
            check.assert_not_called()

    def test_manga_ocr_requires_a_local_directory_for_all_three_loaders(self) -> None:
        from ballontranslator.modules.ocr import ocr_manga
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ocr_manga.AutoImageProcessor, 'from_pretrained') as image, \
                patch.object(ocr_manga.AutoTokenizer, 'from_pretrained') as tokenizer, \
                patch.object(ocr_manga.VisionEncoderDecoderModel, 'from_pretrained') as model:
            with self.assertRaisesRegex(FileNotFoundError, 'manga-missing'):
                ocr_manga.MangaOcr(str(Path(tmp, 'manga-missing')))
            image.assert_not_called()
            ocr_manga.MangaOcr(tmp)
            for load in (image, tokenizer, model):
                self.assertEqual(load.call_args.args, (tmp,))
                self.assertTrue(load.call_args.kwargs['local_files_only'])
