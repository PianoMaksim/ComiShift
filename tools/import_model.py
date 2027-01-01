"""Register one verified, local Sakura or GalTransl GGUF with the bundled Ollama."""
import argparse
from contextlib import closing
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import sys
from typing import BinaryIO, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portable import PORT, ROOT, Session


class Model(NamedTuple):
    tag: str
    filename: str
    repository: str
    size: int
    sha256: str


MODELS = (
    Model('sakura-local:7b-iq4-xs', 'sakura-7b-qwen2.5-v1.0-iq4xs.gguf',
          'Sakura-7B-Qwen2.5-v1.0-GGUF', 4250298208,
          '30e82ca13bc1e321f4f7b77459d533d483d46200522dc5c31eef9d2f2a6335d6'),
    Model('galtransl-local:4b-q6-k', 'Galtransl-v4-4B-2601.gguf',
          'GalTransl-v4-4B-2601', 3306256992,
          '875d5f1f44981fce3c99a032c180cb0d66563bdd39aa27c0ee6a17676bc9e2cd'),
)


def _request(conn: HTTPConnection, method: str, path: str, data: bytes | BinaryIO | None = None,
             headers: dict[str, str] | None = None) -> dict:
    conn.request(method, path, body=data, headers=headers or {})
    with conn.getresponse() as reply:
        payload = reply.read()
        if reply.status not in (200, 201):
            raise RuntimeError(f'Ollama {path} 返回 HTTP {reply.status}，请查看 logs/ollama.log。')
    result = json.loads(payload or b'{}')
    if not isinstance(result, dict) or 'error' in result:
        raise RuntimeError('Ollama 回复异常，请查看 logs/ollama.log。')
    return result


def _register(conn: HTTPConnection, model: Model, source: BinaryIO, license_text: str) -> None:
    entries = _request(conn, 'GET', '/api/tags').get('models')
    if not isinstance(entries, list):
        raise RuntimeError('无法确认已有模型，已停止导入。')
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('name'), str):
            raise RuntimeError('模型列表格式异常，已停止导入。')
        if entry['name'].casefold() == model.tag.casefold():
            raise FileExistsError(f'{model.tag} 已存在，不覆盖。')

    digest = 'sha256:' + model.sha256
    blob = ROOT / 'models/ollama/blobs' / ('sha256-' + model.sha256)
    if blob.exists():
        # Ollama may reuse an existing blob by name alone.
        with blob.open('rb') as saved:
            if hashlib.file_digest(saved, 'sha256').hexdigest() != model.sha256:
                raise ValueError('私有库中已有同名文件，校验不符，已停止导入。')
    else:
        _request(conn, 'POST', '/api/blobs/' + digest, source,
                 {'Content-Length': str(model.size), 'Content-Type': 'application/octet-stream'})
    spec = {
        'model': model.tag, 'files': {model.filename: digest}, 'stream': False,
        'template': '{{ .Prompt }}', 'parameters': {'stop': ['<|im_end|>', '<|im_start|>']},
        'license': f'Published by SakuraLLM: https://huggingface.co/SakuraLLM/{model.repository}\n\n{license_text}',
    }
    result = _request(conn, 'POST', '/api/create', json.dumps(spec).encode(),
                      {'Content-Type': 'application/json'})
    if result.get('status') != 'success':
        raise RuntimeError('Ollama 未确认导入成功，请查看 logs/ollama.log。')


def import_model(path: Path) -> str:
    """Identify by contents, never by a caller-supplied repository or tag."""
    if path.drive.startswith('\\\\') or not path.is_file():
        raise ValueError('请提供本地 GGUF 文件路径。')
    with path.open('rb') as source:
        size = os.fstat(source.fileno()).st_size
        model = next((item for item in MODELS if item.size == size), None)
        if model is None or hashlib.file_digest(source, 'sha256').hexdigest() != model.sha256:
            raise ValueError('文件大小或 SHA-256 不符，请按 docs/MODELS.md 核对模型版本。')
        source.seek(0)
        license_text = (ROOT / 'docs/CC-BY-NC-SA-4.0.txt').read_text(encoding='utf-8')
        if not license_text.strip():
            raise ValueError('缺少 CC BY-NC-SA 4.0 许可正文。')
        # Session owns the folder lock, the loopback port check and the server job.
        with Session(busy_message='请先关闭本目录正在运行的 ComiShift，再重新导入模型。') as session:
            session.env['OLLAMA_NOPRUNE'] = '1'
            name, version = model.tag.split(':')
            for base in ('manifests/registry.ollama.ai', 'manifests-v2/ollama.com'):
                if (ROOT / 'models/ollama' / base / 'library' / name / version).exists():
                    raise FileExistsError(f'{model.tag} 已有模型清单，不覆盖。')
            with session.workers(keep_alive='0'), closing(
                HTTPConnection('127.0.0.1', PORT, timeout=600, blocksize=1024 * 1024)
            ) as conn:
                _register(conn, model, source, license_text)
    return model.tag


def main() -> int:
    parser = argparse.ArgumentParser(description='将已下载的 Sakura 或 GalTransl GGUF 导入本目录的私有 Ollama。')
    parser.add_argument('file', type=Path, help='本地 GGUF 文件路径')
    args = parser.parse_args()
    print('正在校验并导入，可能需要几分钟。', flush=True)
    try:
        tag = import_model(args.file)
    except (OSError, ValueError, RuntimeError, HTTPException) as error:
        print(f'未完成导入。{error}', file=sys.stderr)
        return 1
    print(f'已导入 {tag}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
