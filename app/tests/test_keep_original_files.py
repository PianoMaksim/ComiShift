"""Project checks and export of original artwork without the editor or inference stack."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
sys.path.insert(0, str(TOOLS))

import launch  # noqa: E402


class KeptPageCase(unittest.TestCase):
    page = '封面.png'

    def setUp(self) -> None:
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(launch, 'PROJECTS', base / '工程'))
        self.enterContext(patch.object(launch, 'OUTPUT', base / '翻译结果'))
        self.base = base
        image = Image.new('RGB', (80, 120), 'black')
        image.putpixel((13, 25), (255, 255, 255))
        image.save(base / self.page)
        self.folder, = launch.import_inputs([base / self.page])[0]
        self.project = self.folder / f'imgtrans_{self.folder.name}.json'
        (self.folder / 'mask').mkdir()
        Image.new('L', image.size).save(self.folder / 'mask' / self.page)
        self.kept = {'text': ['…！'], 'translation': '', 'keep_original': True}

    def save(self, blocks: list[dict], flags: int) -> None:
        launch.write(self.project, {'pages': {self.page: blocks},
                                    'image_info': {self.page: {'finish_code': flags}}})
        if flags & 4:
            original = (self.folder / self.page).read_bytes()
            for stage in ('inpainted', 'result'):
                (self.folder / stage).mkdir()
                (self.folder / stage / self.page).write_bytes(original)


class KeepOriginalFilesTests(KeptPageCase):
    def test_kept_page_completes_and_exports_once(self) -> None:
        self.save([self.kept], 15)
        scan = launch.ChapterScan(self.folder)
        status = launch.chapter_status(self.folder, {}, scan=scan)
        self.assertTrue(status['complete'])
        self.assertEqual((status['stage'], status['resume'], status['missing']), (None, [], {}))
        self.assertEqual(status['checks'], [])
        self.assertEqual(launch.export_results(self.folder, {}, scan=scan), 1)
        self.assertEqual((launch.chapter_output(self.folder) / self.page).read_bytes(),
                         (self.folder / self.page).read_bytes())
        self.assertEqual(launch.export_results(self.folder, {}), 0)

    def test_mixed_page_only_excuses_explicit_keep_with_source(self) -> None:
        valid = [self.kept, {'text': ['行こう'], 'translation': '走吧'}]
        self.save(valid, 11)
        self.assertEqual(launch.stage_targets(self.folder, 4, {}, set()), ([self.page], set()))
        missing = [{'text': ['…！']}, dict(self.kept, text=[' ']),
                   dict(self.kept, rich_text='<b>修改</b>'), dict(self.kept, translation='  '),
                   *(dict(self.kept, keep_original=v) for v in (False, None, 'yes', 1))]
        self.save(valid + missing, 11)
        self.assertEqual(launch.pages_missing_text(self.folder), {self.page: list(range(3, 11))})
        self.assertEqual(launch.stage_targets(self.folder, 4, {}, set()), ([], {self.page}))
        with self.assertRaisesRegex(ValueError, '第 3 框'):
            launch.verify_text(self.folder)
