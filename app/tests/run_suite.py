"""Run from app/ with python -B -m tests.run_suite [test_bubble_layout ...].

Use --core for the portable editor's daily checks. Omit it and module names
for a full release run. Both modes use the same isolation and count checks.

Qt state and global registries are process-local. Start one interpreter per module.
The table counts test methods. "started" is unittest's testsRun, which includes
whole-method skips. "ran" excludes them. Skipped subtests are reported separately.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TESTS = Path(__file__).resolve().parent
COLUMNS = ('defined', 'collected', 'started', 'ran', 'failed', 'errors', 'skipped', 'sub_skips')


# Explicit names make a moved or missing core module fail before the run.
CORE_MODULES = (
    'test_portable_policy', 'test_portable_offline_ui', 'test_portable_dependencies',
    'test_portable_chapter_list', 'test_portable_chapter_panel', 'test_portable_chapters',
    'test_chapter_actions', 'test_chapter_rerun', 'test_queue_translation_recovery',
    'test_portable_exports', 'test_portable_partial_cleanup', 'test_portable_rerun_review',
    'test_keep_original_files', 'test_keep_original_tools', 'test_original_text',
    'test_review_acknowledgement', 'test_portable_requests', 'test_config_recovery',
    'test_project_file_safety', 'test_canvas_save_state', 'test_global_replace',
    'test_name_glossary_safety', 'test_name_recovery_corrupt', 'test_name_rename_preview',
    'test_name_render_recovery', 'test_name_table', 'test_local_novel_translator',
    'test_manga_ocr_processor', 'test_manga_punctuation', 'test_koharu_detector',
    'test_inpaint_helper', 'test_inpaint_gpu_handoff', 'test_canvas_inpaint_lifecycle',
    'test_overlay_coverage', 'test_erase_mask', 'test_page_mask_state', 'test_restore_record',
    'test_drawn_detection', 'test_drawn_geometry', 'test_drawn_guards', 'test_hand_drawn',
    'test_selected_layout', 'test_selected_run', 'test_partial_redraw',
    'test_overlay_editing', 'test_text_style_history',
    'test_brush_lines', 'test_magic_wand_canvas', 'test_bubble_partition',
    'test_bubble_layout', 'test_bubble_editing', 'test_font_size_editing',
    'test_reference_pane', 'test_typed_text_effect_renderer',
    'test_vertical_alignment', 'test_vertical_roman_alignment', 'test_vertical_japanese_punctuation',
    'test_vertical_interaction', 'test_vertical_combined_whitespace', 'test_lazy_metadata',
    'test_proj_imgtrans_translation_context', 'test_portable_text_io',
)


def _test_ids(suite: unittest.TestSuite) -> list[str]:
    ids = []
    for test in suite:
        ids.extend(_test_ids(test) if isinstance(test, unittest.TestSuite) else [test.id()])
    return ids


def _offline(event: str, args: tuple) -> None:
    # Keep tokenizer fallbacks offline and never query either local Ollama.
    if event == 'socket.getaddrinfo' and args[0] not in ('localhost', '127.0.0.1', '::1'):
        raise OSError('External lookup disabled in tests')
    if event == 'socket.connect':
        address = args[1]
        if address[0] not in ('127.0.0.1', '::1') or address[1] in (11434, 18434):
            raise ConnectionRefusedError('Non-test endpoint')


def _worker(module: str, report: Path) -> None:
    sys.addaudithook(_offline)
    sys.argv = sys.argv[:1]
    try:
        tests = importlib.import_module('tests.' + module)
    except Exception:
        report.write_text('{"import_error": true}', encoding='utf8')
        raise
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(tests)
    if loader.errors:
        raise RuntimeError('\n'.join(loader.errors))
    ids = _test_ids(suite)
    if 'qtpy.QtWidgets' in sys.modules:
        from tests._qt_fonts import ensure_test_fonts
        ensure_test_fonts()
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    # unittest records every failed subTest separately. A method with a skip
    # inside a loop can still pass or fail its other iterations.
    errors = {getattr(t, 'test_case', t).id() for t, _ in result.errors}
    failures = {getattr(t, 'test_case', t).id() for t, _ in result.failures} - errors
    skipped = sum(not hasattr(t, 'test_case') for t, _ in result.skipped)
    for test, reason in result.skipped:
        print('SKIP', test.id(), reason)
    report.write_text(json.dumps(dict(
        ids=ids, started=result.testsRun, ran=result.testsRun - skipped,
        failed=len(failures), errors=len(errors),
        skipped=skipped, sub_skips=len(result.skipped) - skipped,
        success=result.wasSuccessful(),
    )), encoding='utf8')


def _run(path: Path) -> tuple[Counter, str, str]:
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as exc:
        return Counter(), 'syntax error', str(exc)
    counts = Counter(defined=sum(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_')
        for node in ast.walk(tree)
    ))
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', OLLAMA_HOST='127.0.0.1:1',
               HF_HUB_OFFLINE='1', PIP_NO_INDEX='1')
    with TemporaryDirectory() as folder:
        report = Path(folder) / 'result.json'
        try:
            process = subprocess.run(
                [sys.executable, '-B', '-X', 'utf8', '-m', 'tests.run_suite', '--worker',
                 path.stem, str(report)], cwd=TESTS.parent, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding='utf8', errors='replace', timeout=240,
            )
        except subprocess.TimeoutExpired:
            return counts, 'timeout', ''
        data = json.loads(report.read_text(encoding='utf8')) if report.exists() else {}
        if data.get('import_error'):
            return counts, 'import error', process.stdout
        if process.returncode or not data:
            return counts, f'worker error ({process.returncode})', process.stdout
    ids = data.pop('ids')
    success = data.pop('success')
    counts.update(data, collected=len(ids))
    if not ids:
        status = 'zero collected'
    elif len(set(ids)) != len(ids) or counts['defined'] != len(ids) or counts['started'] != len(ids):
        status = 'check collection'
    else:
        status = 'OK' if success else 'FAILED'
    log = process.stdout
    if status == 'OK':
        log = '\n'.join(line for line in log.splitlines() if line.startswith('SKIP '))
    return counts, status, log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modules', nargs='*')
    parser.add_argument('--core', action='store_true', help='run the portable workflow checks only')
    parser.add_argument('-j', type=int, default=1, help='parallel module processes')
    args = parser.parse_args()
    paths = {path.stem: path for path in sorted(TESTS.glob('test_*.py'))}
    if args.core and args.modules:
        parser.error('Choose either --core or explicit module names')
    names = CORE_MODULES if args.core else args.modules or list(paths)
    if not names or set(names) - paths.keys() or len(names) != len(set(names)) or args.j < 1:
        parser.error('Expected unique test module names and a positive worker count')
    totals = Counter()
    issues = []
    print(*COLUMNS, 'module', 'status', flush=True)
    with ThreadPoolExecutor(args.j) as pool:
        results = pool.map(_run, [paths[name] for name in names])
        for name, (counts, status, log) in zip(names, results):
            totals.update(counts)
            if status != 'OK':
                issues.append(name)
            print(*(counts[key] for key in COLUMNS), name, status, flush=True)
            if log:
                print(log, file=sys.stderr, flush=True)
    print(*(totals[key] for key in COLUMNS), 'TOTAL', len(names), 'modules')
    if issues:
        print('Check:', *issues)
    return int(bool(issues))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        _worker(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit(main())
