"""Results of a photo list: saved to one folder per run, inside the user's Downloads folder.

The page sends the photos one at a time with the same batch id. A long list then never
has to fit in the browser's memory, and finished photos are kept whatever happens next.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from uuid import UUID

from flask import Blueprint, abort, jsonify, send_file

_KEEP = 64
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

photos = Blueprint('batch', __name__, url_prefix='/api/batch')
_lock = Lock()
_batches: OrderedDict[str, 'Batch'] = OrderedDict()
_root: Path | None = None


class SaveError(Exception):
    """The results folder cannot be written."""


@dataclass
class Batch:
    folder: Path
    names: dict[str, str] = field(default_factory=dict)  # page's item id → file name


def _downloads() -> Path:
    if sys.platform == 'win32':
        # Asked from Windows because people move this folder to another drive.
        import ctypes
        folder_id = (ctypes.c_byte*16).from_buffer_copy(UUID('374de290-123f-4565-9164-39c4925e467b').bytes_le)
        path = ctypes.c_wchar_p()
        failed = ctypes.windll.shell32.SHGetKnownFolderPath(folder_id, 0, None, ctypes.byref(path))
        found = path.value
        ctypes.windll.ole32.CoTaskMemFree(path)
        if not failed and found:
            return Path(found)
    return Path.home()/'Downloads'


def output_root() -> Path:
    return _root or _downloads()/'SR Lab'


def set_output_root(folder: str | Path) -> None:
    global _root
    _root = Path(folder).resolve()


def _free(taken, name: str, ending: str = '') -> str:
    n, found = 1, name+ending
    while taken(found):
        n += 1
        found = f'{name} ({n}){ending}'
    return found


def _open(batch_id: str) -> Batch:
    if batch_id not in _batches:
        root = output_root()
        name = _free(lambda n: (root/n).exists(), f'{datetime.now():%Y-%m-%d %H.%M.%S}')
        _batches[batch_id] = Batch(root/name)
        while len(_batches) > _KEEP:
            _batches.popitem(last=False)
    return _batches[batch_id]


def save(batch_id: str, item: str, source: str, ending: str, data: bytes) -> dict:
    """Write one result, named after the photo it came from. Sending an item again replaces its file."""
    with _lock:
        batch = _open(batch_id)
        if item not in batch.names:
            stem = _UNSAFE.sub('_', Path(source).stem)[:120].strip(' .') or 'photo'
            used = {name.casefold() for name in batch.names.values()}
            batch.names[item] = _free(lambda n: n.casefold() in used, stem, ending)
        name = batch.names[item]
    # Written beside the final name first, so a full disk never leaves half a photo.
    partial = batch.folder/f'{name}.part'
    try:
        batch.folder.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        os.replace(partial, batch.folder/name)
    except OSError as error:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise SaveError(f'Không lưu được vào {batch.folder}. Kiểm tra dung lượng ổ đĩa và quyền ghi.') from error
    return {'name': name, 'folder': str(batch.folder), 'bytes': len(data)}


def _find(batch_id: str) -> Batch:
    with _lock:
        batch = _batches.get(batch_id)
    if batch is None or not batch.folder.is_dir():
        abort(404)
    return batch


@photos.get('')
def root_endpoint():
    return jsonify(folder=str(output_root()))


@photos.get('/<batch_id>/<name>')
def file_endpoint(batch_id, name):
    batch = _find(batch_id)
    if name not in batch.names.values() or not (batch.folder/name).is_file():
        abort(404)
    return send_file(batch.folder/name)


@photos.post('/<batch_id>/show')
def show_endpoint(batch_id):
    """Open the results folder in the file manager."""
    folder = _find(batch_id).folder
    if sys.platform == 'win32':
        os.startfile(folder)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(folder)])
    return '', 204
