"""Run one local inpainter in a process of its own, for the drawing brush.

The editor starts it with ``BOOTSTRAP`` and talks to it over the standard
streams (``ui/inpaint_helper.py``). An inpaint stuck in native code can then be
ended together with its process, which a thread inside the editor cannot be.
The editor sends a stroke here only once the module's files and packages are
in place; this process downloads and installs nothing.

A message, in either direction, is a 4-byte big-endian length, that many bytes
of UTF-8 JSON, then the raw bytes of every array the JSON lists under
``arrays`` (``name``, ``shape``, ``dtype``), in that order.

Request: ``{'op': 'inpaint', 'id', 'module', 'params', 'limits'}`` with the
arrays ``img`` and ``mask``. ``params`` are the module's settings as plain
values; ``limits`` are the seconds the editor allows for ``load`` and
``inpaint``, used only to write every thread's stack to stderr shortly before
the editor gives up.

Replies: ``{'op': 'step', 'id', 'step'}`` as the request moves on
(``importing``, ``loading_model``, ``inpainting``), then
``{'op': 'result', 'id'}`` with the array ``inpainted``, or
``{'op': 'error', 'id', 'message'}``.
"""
import faulthandler
import json
import os
import struct
import sys
import traceback
from typing import BinaryIO, Callable, Optional

import numpy as np

# The ``python -c`` program that runs this module. Replies go to the process's
# stdout, so that descriptor is set aside and stdout pointed at stderr before
# any package is imported: whatever an import or a model prints stays out of
# the reply stream.
BOOTSTRAP = ('import os; replies = os.dup(1); os.dup2(2, 1); '
             'from ballontranslator.modules.inpaint.helper import main; main(replies)')

_LENGTH = struct.Struct('>I')
# The stacks are written this long before the editor's limit, so they reach its log.
_STACKS_BEFORE_LIMIT_S = 2.0


def encode_message(header: dict, arrays: Optional[dict[str, np.ndarray]] = None) -> bytes:
    """One message as bytes.

    >>> data = encode_message({'op': 'result', 'id': 1}, {'inpainted': np.zeros((1, 2), np.uint8)})
    >>> header, arrays = take_message(bytearray(data))
    >>> header['op'], arrays['inpainted'].shape
    ('result', (1, 2))
    """
    arrays = arrays or {}
    header = dict(header, arrays=[
        {'name': name, 'shape': list(array.shape), 'dtype': array.dtype.str} for name, array in arrays.items()
    ])
    text = json.dumps(header).encode('utf-8')
    return b''.join([_LENGTH.pack(len(text)), text,
                     *(np.ascontiguousarray(array).tobytes() for array in arrays.values())])


def take_message(buffer: bytearray) -> Optional[tuple[dict, dict[str, np.ndarray]]]:
    """Remove and return the first complete message in ``buffer``; None while bytes are still missing.

    >>> buffer = bytearray(encode_message({'op': 'step', 'id': 1, 'step': 'inpainting'}))
    >>> take_message(buffer[:5]) is None
    True
    >>> take_message(buffer)[0]['step'], len(buffer)
    ('inpainting', 0)
    """
    if len(buffer) < _LENGTH.size:
        return None
    (size,) = _LENGTH.unpack_from(buffer)
    start = _LENGTH.size + size
    if len(buffer) < start:
        return None
    header = json.loads(bytes(buffer[_LENGTH.size:start]))
    counts = [int(np.prod(spec['shape'])) for spec in header['arrays']]
    sizes = [count * np.dtype(spec['dtype']).itemsize for spec, count in zip(header['arrays'], counts)]
    if len(buffer) < start + sum(sizes):
        return None
    arrays = {}
    for spec, count, nbytes in zip(header['arrays'], counts, sizes):
        # A copy: the arrays outlive the buffer, and inpainters may write to their input.
        arrays[spec['name']] = np.frombuffer(
            buffer, dtype=spec['dtype'], count=count, offset=start).reshape(spec['shape']).copy()
        start += nbytes
    del buffer[:start]
    return header, arrays


class _Inpainter:
    """The one loaded module, replaced when a request names another module or other settings."""

    def __init__(self) -> None:
        self.key: Optional[tuple[str, str]] = None
        self.module = None

    def get(self, name: str, params: dict, step: Callable[[str], None]):
        key = (name, json.dumps(params, sort_keys=True))
        if self.module is not None and self.key == key:
            return self.module
        if self.module is not None:
            module, self.module = self.module, None
            module.unload_model(empty_cache=True)
        # As ModuleThread._set_module does in the editor, without its file preparation.
        step('importing')
        from ballontranslator.modules import INPAINTERS
        module_class = INPAINTERS.resolve_module(name)
        if module_class is None:
            raise ValueError(f'Unknown inpainter module: {name}')
        module = module_class(**params)
        step('loading_model')
        module.load_model()
        self.module, self.key = module, key
        return module


def _stacks_before(limit: object) -> None:
    """Have every thread's stack written to stderr shortly before ``limit`` seconds pass.

    faulthandler's watchdog needs no interpreter lock, so it still reports
    when this process hangs inside native code.
    """
    faulthandler.cancel_dump_traceback_later()
    if isinstance(limit, (int, float)) and limit > 0:
        faulthandler.dump_traceback_later(max(limit - _STACKS_BEFORE_LIMIT_S, limit / 2), file=sys.stderr)


def serve(requests: BinaryIO, replies: BinaryIO) -> None:
    """Answer inpaint requests until the editor closes the request stream."""
    inpainter = _Inpainter()
    buffer = bytearray()

    def reply(header: dict, arrays: Optional[dict[str, np.ndarray]] = None) -> None:
        replies.write(encode_message(header, arrays))
        replies.flush()

    while True:
        message = take_message(buffer)
        if message is None:
            chunk = requests.read1(1 << 20)
            if not chunk:
                # The editor closed the pipe, or is gone.
                return
            buffer += chunk
            continue
        header, arrays = message
        ident = header.get('id')
        limits = header.get('limits') or {}

        def step(name: str) -> None:
            reply({'op': 'step', 'id': ident, 'step': name})

        try:
            _stacks_before(limits.get('load'))
            module = inpainter.get(header['module'], header['params'], step)
            _stacks_before(limits.get('inpaint'))
            step('inpainting')
            inpainted = module.inpaint(arrays['img'], arrays['mask'])
            faulthandler.cancel_dump_traceback_later()
            reply({'op': 'result', 'id': ident}, {'inpainted': inpainted})
        except Exception as error:
            faulthandler.cancel_dump_traceback_later()
            traceback.print_exc()
            reply({'op': 'error', 'id': ident, 'message': f'{type(error).__name__}: {error}'})


def main(replies: int) -> None:
    """Serve requests from stdin, answering on the descriptor ``BOOTSTRAP`` set aside."""
    requests = os.fdopen(os.dup(0), 'rb')
    # Nothing else may read from the request stream.
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    serve(requests, os.fdopen(replies, 'wb'))
