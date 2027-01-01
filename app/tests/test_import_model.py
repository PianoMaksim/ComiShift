"""Offline import tests using a temporary model library and a fake private server."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import import_model as importer
import portable


def response(status: int, data: dict | None = None) -> BytesIO:
    stream = BytesIO(json.dumps(data).encode() if data is not None else b'')
    stream.status = status
    return stream


class ImportModelTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(importer, 'ROOT', root))
        (root / 'docs').mkdir()
        (root / 'docs/CC-BY-NC-SA-4.0.txt').write_text('License text', encoding='utf-8')
        self.path = root / '改过名字的 权重.gguf'
        self.content = b'GGUF sample'
        self.path.write_bytes(self.content)
        self.model = importer.MODELS[0]._replace(
            size=len(self.content), sha256=hashlib.sha256(self.content).hexdigest())
        self.enterContext(patch.object(importer, 'MODELS', (self.model,)))
        self.session = self.enterContext(patch.object(importer, 'Session'))
        self.connect = self.enterContext(patch.object(importer, 'HTTPConnection'))
        self.conn = self.connect.return_value

    def test_registers_only_verified_bytes_and_uses_fixed_tag_and_license(self) -> None:
        uploads = []

        def capture(method, path, body, headers):
            if path.startswith('/api/blobs/'):
                uploads.append((path, body.read(), headers['Content-Length']))

        self.conn.request.side_effect = capture
        self.conn.getresponse.side_effect = [
            response(200, {'models': []}), response(201), response(200, {'status': 'success'}),
        ]
        self.assertEqual(importer.import_model(self.path), 'sakura-local:7b-iq4-xs')
        self.assertEqual(self.connect.call_args.args, ('127.0.0.1', 18434))
        self.assertEqual(uploads, [('/api/blobs/sha256:' + self.model.sha256, self.content, str(self.model.size))])
        self.assertEqual(self.conn.request.call_args.args, ('POST', '/api/create'))
        spec = json.loads(self.conn.request.call_args.kwargs['body'])
        self.assertEqual(spec['files'], {self.model.filename: 'sha256:' + self.model.sha256})
        self.assertNotIn('from', spec)
        self.assertEqual(spec['model'], self.model.tag)
        self.assertIn('SakuraLLM/' + self.model.repository, spec['license'])
        self.assertIn('License text', spec['license'])
        self.assertEqual(self.path.read_bytes(), self.content)
        self.conn.close.assert_called_once()

    def test_invalid_digest_never_opens_session(self) -> None:
        self.path.write_bytes(b'X' * self.model.size)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            importer.import_model(self.path)
        self.session.assert_not_called()

    def test_existing_manifest_prevents_startup(self) -> None:
        manifest = self.path.parent / 'models/ollama/manifests-v2/ollama.com/library/sakura-local/7b-iq4-xs'
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            importer.import_model(self.path)
        self.connect.assert_not_called()
        self.assertEqual(manifest.read_bytes(), b'original')

    def test_existing_tag_malformed_list_and_redirect_never_write(self) -> None:
        for reply, error in (
            (response(200, {'models': [{'name': self.model.tag.upper()}]}), FileExistsError),
            (response(200, {}), RuntimeError), (response(307), RuntimeError),
        ):
            with self.subTest(status=reply.status):
                self.conn.reset_mock()
                self.conn.getresponse.return_value = reply
                with self.assertRaises(error):
                    importer.import_model(self.path)
                self.conn.request.assert_called_once_with('GET', '/api/tags', body=None, headers={})

    def test_busy_app_requests_close_without_contacting_ollama(self) -> None:
        # A distinct Windows event keeps this test independent of running installations.
        self.enterContext(patch.object(portable, 'EVENT', 'Local\\CrimsonTest-' + self.path.parent.name))
        self.enterContext(patch.object(portable, 'LOGS', self.path.parent))
        self.enterContext(patch.object(portable, 'environment', return_value={}))
        self.session.side_effect = portable.Session
        with portable.Session():
            with self.assertRaisesRegex(RuntimeError, '请先关闭.*ComiShift.*导入'):
                importer.import_model(self.path)
            with self.assertRaisesRegex(RuntimeError, '请切换到已打开的窗口'):
                with portable.Session():
                    self.fail('duplicate session')
        self.connect.assert_not_called()

    def test_occupied_port_aborts_before_contact(self) -> None:
        workers = self.session.return_value.__enter__.return_value.workers
        workers.return_value.__enter__.side_effect = RuntimeError('端口被占用')
        with self.assertRaisesRegex(RuntimeError, '端口被占用'):
            importer.import_model(self.path)
        self.connect.assert_not_called()

    def test_bad_existing_blob_is_preserved(self) -> None:
        blob = self.path.parent / 'models/ollama/blobs' / ('sha256-' + self.model.sha256)
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b'corrupt')
        self.conn.getresponse.return_value = response(200, {'models': []})
        with self.assertRaisesRegex(ValueError, '校验不符'):
            importer.import_model(self.path)
        self.assertEqual(blob.read_bytes(), b'corrupt')
        self.assertEqual(self.conn.request.call_count, 1)
