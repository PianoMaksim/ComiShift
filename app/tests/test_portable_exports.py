"""Regression coverage for portable output ownership and atomic publication."""
from collections import Counter
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import Mock, patch

from PIL import Image

tools_path = os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))
sys.path.insert(0, tools_path)
import launch


class ChapterExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(launch, 'PROJECTS', self.root / 'projects'))
        self.enterContext(patch.object(launch, 'OUTPUT', self.root / 'out'))
        self.config = {'imgsave_ext': '.png'}

    def page(self, file: Path, color: str) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (18, 20), color).save(file)

    def finish(self, folder: Path, color: str) -> bytes:
        pages = {p.name: [] for p in launch.image_files(folder)}
        for name in pages:
            file = folder / 'result' / (Path(name).stem + '.png')
            self.page(file, color)
        launch.write(folder / f'imgtrans_{folder.name}.json',
                     {'pages': pages, 'image_info': {name: {'finish_code': 15} for name in pages}})
        return file.read_bytes()

    def import_one(self) -> Path:
        volume = self.root / 'volume'
        self.page(volume / '001.png', 'white')
        return launch.import_inputs([volume])[0][0]

    def test_library_scan_reads_each_project_and_name_record_once_and_observes_the_next_edit(self) -> None:
        from ballontranslator.ui.portable_chapter_ui import scan_chapters
        folder = self.import_one()
        old = self.finish(folder, 'red')
        self.assertEqual(launch.export_results(folder, self.config), 1)
        export = launch.chapter_output(folder) / '001.png'
        project, names = folder / f'imgtrans_{folder.name}.json', folder / '.人名复核.json'
        launch.write(names, {'pages': [], 'notes': {}})
        reads = Counter()
        open_file = Path.open

        def count(path: Path, *args, **kwargs):
            if path in (project, names):
                reads[path] += 1
            return open_file(path, *args, **kwargs)

        with patch.object(Path, 'open', count):
            states, missing = scan_chapters(self.config, set(), [folder])
        self.assertTrue(states[folder]['complete'])
        self.assertEqual(missing, [])
        self.assertEqual(reads, {project: 1, names: 1})
        launch.write(names, {'pages': ['001.png'], 'notes': {}})
        self.finish(folder, 'green')
        states, _ = scan_chapters(self.config, set(), [folder])
        self.assertEqual(states[folder]['name_renders'], ['001.png'])
        self.assertEqual(export.read_bytes(), old)

    def test_export_observes_changes_made_after_the_row_was_read(self) -> None:
        from ballontranslator.ui import portable_chapter_ui as ui
        folder = self.import_one()
        old = self.finish(folder, 'red')
        launch.export_results(folder, self.config)
        export = launch.chapter_output(folder) / '001.png'
        self.finish(folder, 'green')
        project, names = folder / f'imgtrans_{folder.name}.json', folder / '.人名复核.json'
        saved = project.read_bytes()
        status = ui.chapter_status
        for change in ('hold render', 'clear progress', 'remove page', 'remove archived original'):
            with self.subTest(change=change):
                if change == 'remove archived original':
                    archived = folder / launch.ARCHIVE_DIR / '移出-1' / 'old.png'
                    self.page(archived, 'white')
                    data = launch.read(project)
                    data['pages']['old.png'] = []
                    launch.write(project, data)

                def edit(*args, **kwargs):
                    row = status(*args, **kwargs)
                    if change == 'hold render':
                        launch.write(names, {'pages': ['001.png'], 'notes': {}})
                    elif change == 'clear progress':
                        data = launch.read(project)
                        data['image_info']['001.png']['finish_code'] = 3
                        launch.write(project, data)
                    elif change == 'remove page':
                        (folder / '001.png').rename(folder / 'page.bak')
                    else:
                        archived.unlink()
                    return row
                with patch.object(ui, 'chapter_status', side_effect=edit):
                    states, _ = ui.scan_chapters(self.config, set(), [folder])
                self.assertTrue(states[folder]['complete'])
                self.assertEqual(export.read_bytes(), old)
                names.unlink(missing_ok=True)
                project.write_bytes(saved)
                if change == 'remove page':
                    (folder / 'page.bak').rename(folder / '001.png')

    def test_nested_folder_pdf_and_archive_names_ignore_case_and_reopen_in_place(self) -> None:
        volume = self.root / 'series'
        self.page(volume / 'CH1' / '001.png', 'white')
        self.page(volume / 'ch1.pdf', 'black')
        with zipfile.ZipFile(volume / 'Ch1.cbz', 'w') as archive:
            archive.write(volume / 'CH1' / '001.png', '001.png')
        folders, errors = launch.import_inputs([volume])
        self.assertEqual(errors, [])
        self.assertEqual(len(folders), 3)
        outputs = [launch.chapter_output(folder) for folder in folders]
        self.assertEqual({p.name.casefold() for p in outputs}, {'ch1', 'ch1 (2)', 'ch1 (3)'})
        for folder, output, color in zip(folders, outputs, ['red', 'green', 'blue']):
            result = self.finish(folder, color)
            self.assertEqual(launch.export_results(folder, self.config), 1)
            self.assertEqual((output / '001.png').read_bytes(), result)
        self.assertEqual(launch.import_inputs([volume]), (folders, []))
        self.assertEqual([launch.chapter_output(f) for f in folders], outputs)
        self.assertEqual([launch.export_results(f, self.config) for f in folders], [0, 0, 0])

    def test_folder_and_pdf_inside_one_archive_have_distinct_import_sources(self) -> None:
        data, pdf = io.BytesIO(), io.BytesIO()
        Image.new('RGB', (20, 20), 'red').save(data, 'PNG')
        Image.new('RGB', (40, 40), 'blue').save(pdf, 'PDF')
        book = self.root / 'book.zip'
        with zipfile.ZipFile(book, 'w') as archive:
            archive.writestr('1/001.png', data.getvalue())
            archive.writestr('1.pdf', pdf.getvalue())
        folders, errors = launch.import_inputs([book])
        self.assertEqual(errors, [])
        self.assertEqual(len(folders), 2)
        self.assertEqual(len({launch.chapter_output(f) for f in folders}), 2)
        self.assertEqual(launch.import_inputs([book]), (folders, []))

    def test_image_shaped_subfolder_cannot_block_parent_or_child_exports(self) -> None:
        volume = self.root / 'book'
        self.page(volume / 'cover.jpg', 'white')
        self.page(volume / 'cover.png' / 'part' / 'p1.png', 'white')
        parent, child = launch.import_inputs([volume])[0]
        child_image = self.finish(child, 'red')
        cover_image = self.finish(parent, 'blue')
        for folder in (child, parent):
            self.assertEqual(launch.export_results(folder, self.config), 1)
        output = launch.chapter_output(parent)
        self.assertEqual((output / 'cover.png').read_bytes(), cover_image)
        self.assertEqual((launch.chapter_output(child) / 'p1.png').read_bytes(), child_image)

        # A shipped project may already have a file at the child directory's first component.
        marker = child / launch.MARKER
        state = launch.read(marker)
        state['output'] = (output / 'cover.png' / 'part').relative_to(launch.OUTPUT).as_posix()
        launch.write(marker, state)
        self.assertEqual(launch.export_results(child, self.config), 1)
        self.assertEqual((output / 'cover.png').read_bytes(), cover_image)
        self.assertEqual((launch.chapter_output(child) / 'p1.png').read_bytes(), child_image)

        # Or the directory existed first. Preserve it and its contents when publishing the parent.
        (output / 'cover.png').unlink()
        child_directory = output / 'cover.png' / 'part'
        self.page(child_directory / 'p1.png', 'yellow')
        old = (child_directory / 'p1.png').read_bytes()
        launch.write(marker, state)
        self.assertEqual(launch.export_results(parent, self.config), 1)
        self.assertEqual((launch.chapter_output(parent) / 'cover.png').read_bytes(), cover_image)
        self.assertEqual(launch.chapter_output(child), child_directory)
        self.assertEqual((child_directory / 'p1.png').read_bytes(), old)

    def test_old_colliding_chapters_preserve_disputed_files_and_export_independently(self) -> None:
        volume = self.root / 'book'
        for name in ('a', 'b'):
            self.page(volume / name / '001.png', 'white')
        folders = launch.import_inputs([volume])[0]
        old = launch.chapter_output(folders[0])
        marker = folders[1] / launch.MARKER
        state = launch.read(marker)
        state['output'] = str(old.relative_to(launch.OUTPUT)).replace('\\', '/')
        launch.write(marker, state)
        self.page(old / '001.png', 'yellow')
        before = (old / '001.png').read_bytes()
        self.assertEqual(launch.output_pages(folders), 0)
        # Two background scans can take their inventories before either writes a single image.
        snapshots = [launch.OutputClaims() for folder in folders]
        paths = [launch.chapter_output(f, claims=c) for f, c in zip(folders, snapshots)]
        for folder, path, color in zip(folders, paths, ('red', 'blue')):
            expected = self.finish(folder, color)
            self.assertEqual(launch.export_results(folder, self.config), 1)
            self.assertEqual((path / '001.png').read_bytes(), expected)
        self.assertEqual(len(set(paths + [old])), 3)
        self.assertEqual((old / '001.png').read_bytes(), before)
        self.assertEqual(launch.output_pages(folders), 2)

    def test_broken_second_claim_cannot_expose_disputed_file_to_overwrite_or_recycle(self) -> None:
        volume = self.root / 'book'
        for name in ('a', 'b'):
            self.page(volume / name / '001.png', 'white')
        a, b = launch.import_inputs([volume])[0]
        old = launch.chapter_output(a)
        self.finish(a, 'red')
        self.page(old / '001.png', 'yellow')
        before = (old / '001.png').read_bytes()
        (b / launch.MARKER).write_text('{broken')
        self.assertEqual(launch.output_pages([a]), 0)
        self.assertEqual(launch.export_results(a, self.config), 1)
        private = launch.chapter_output(a)
        self.assertNotEqual(private, old)
        self.finish(a, 'blue')
        launch.export_results(a, self.config)
        self.assertEqual(launch.chapter_output(a), private)
        self.assertEqual((old / '001.png').read_bytes(), before)
        self.assertEqual(launch.chapter_export_files([a])[a], (private / '001.png',))

    def test_recycle_only_confirmed_files_and_preserve_kept_child_and_foreign_pages(self) -> None:
        volume = self.root / 'book'
        self.page(volume / 'cover.png', 'white')
        self.page(volume / 'extra.png', 'white')
        self.page(volume / 's1' / '001.png', 'white')
        cover, child = launch.import_inputs([volume])[0]
        for folder in (cover, child):
            self.finish(folder, 'red')
            launch.export_results(folder, self.config)
        top, sub = launch.chapter_output(cover), launch.chapter_output(child)
        (top / 'extra.png').unlink()
        self.page(top / 'mine.png', 'red')
        self.page(top / 'cover.jpg', 'blue')
        (top / 'notes.txt').write_text('mine')
        self.assertEqual(launch.output_pages([cover]), 1)
        snapshot = launch.chapter_export_files([cover])
        self.assertEqual(snapshot, {cover: (top / 'cover.png',)})
        self.page(top / 'extra.png', 'red')
        moved = []
        def recycle(path: Path) -> None:
            moved.append(path)
            path.rename(self.root / f'recycled-{len(moved)}')
        with patch.object(launch, 'recycle', side_effect=recycle):
            self.assertEqual(launch.delete_chapters([child], False), ([child], []))
            self.assertEqual(launch.delete_chapters([cover], True, confirmed=snapshot), ([cover], []))
        self.assertEqual(moved, [child, cover, top / 'cover.png'])
        for path in (sub / '001.png', top / 'cover.jpg', top / 'mine.png', top / 'extra.png', top / 'notes.txt'):
            self.assertTrue(path.is_file(), path)

    def test_only_listed_chapter_can_be_recycled_even_with_a_damaged_marker(self) -> None:
        folder = self.import_one()
        self.finish(folder, 'red')
        launch.export_results(folder, self.config)
        published = launch.chapter_output(folder) / '001.png'
        (folder / launch.MARKER).write_text('{broken')
        subfolder = folder / 'other'
        subfolder.mkdir()
        launch.write(subfolder / launch.MARKER, {})
        with patch.object(launch, 'recycle') as move:
            gone, errors = launch.delete_chapters([subfolder, folder], False)
        self.assertEqual(gone, [folder])
        self.assertEqual(len(errors), 1)
        self.assertIn(str(subfolder), errors[0])
        move.assert_called_once_with(folder)
        self.assertTrue(published.is_file())

    def test_chapter_preview_checks_saved_progress_and_nonempty_result_during_queue(self) -> None:
        from ballontranslator.ui import portable_chapter_ui as ui
        from types import SimpleNamespace
        folder = self.root / 'project'
        names = {'ready.png': 15, 'unflagged.png': 3, 'empty.png': 15}
        for name in names:
            self.page(folder / name, 'white')
            self.page(folder / 'result' / name, 'red')
        (folder / 'result' / 'empty.png').write_bytes(b'')
        launch.write(folder / 'imgtrans_project.json', {'pages': dict.fromkeys(names, []),
                     'image_info': {name: {'finish_code': bits} for name, bits in names.items()}})
        queue = SimpleNamespace(running=folder, names=['ready.png'], index=0)
        view = Mock(current=None, statuses={}, names=None, names_reading=None, queue=queue)
        with patch.object(ui, 'pcfg', SimpleNamespace(imgsave_ext='.png')):
            for running, stage, wanted in [(folder, 0, set()), (folder, 3, {'ready.png'}), (None, 0, {'ready.png'})]:
                queue.running, queue.index = running, stage
                ui.PortableChapter.show_chapter(view, folder)
                self.assertEqual(view.ui.detail.show_chapter.call_args.args[3], wanted)

    def test_empty_or_interrupted_copy_preserves_previous_export_and_unrelated_temp(self) -> None:
        folder = self.import_one()
        old = self.finish(folder, 'red')
        launch.export_results(folder, self.config)
        target = launch.chapter_output(folder) / '001.png'
        source = folder / 'result' / '001.png'
        target.with_suffix('.png.tmp').write_bytes(b'personal')
        source.write_bytes(b'')
        self.assertEqual(launch.export_results(folder, self.config), 0)
        self.assertEqual(target.read_bytes(), old)
        with self.assertRaisesRegex(OSError, '未写完'):
            launch.export_results(folder, self.config, rendered_names={'001.png'})
        self.page(source, 'green')
        def interrupted(src: Path, dst: Path) -> None:
            dst.write_bytes(b'short')
            raise OSError('copy failed')
        with patch.object(launch.shutil, 'copy2', side_effect=interrupted), self.assertRaisesRegex(OSError, 'copy failed'):
            launch.export_results(folder, self.config, rendered_names={'001.png'})
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(target.with_suffix('.png.tmp').read_bytes(), b'personal')
        self.assertEqual(list(target.parent.glob('.export-*.part')), [])
        self.assertEqual(launch.export_results(folder, self.config, rendered_names={'001.png'}), 1)
        self.assertEqual(target.read_bytes(), source.read_bytes())
