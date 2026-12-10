"""Standard-library atomic files with bounded transient Windows-lock retries."""
import errno
import itertools
import json
import os
from pathlib import Path
import tempfile
import time

_TEMP_COUNTER = itertools.count()
_REPLACE_ATTEMPTS = 40


def _replace_with_retry(temporary, target):
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, target)
            return
        except OSError as error:
            transient = getattr(error, 'winerror', None) in (5, 32) or error.errno == errno.EACCES
            if not transient or attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(min(0.05, 0.01 * (attempt + 1)))


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f'{path.name}.{os.getpid()}.{next(_TEMP_COUNTER)}.'
    descriptor, temporary = tempfile.mkstemp(prefix=prefix, suffix='.tmp', dir=path.parent)
    # A failed write/replace leaves its unique file as evidence. Each retry
    # reuses the flushed payload rather than repeating a learner operation.
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    _replace_with_retry(temporary, path)
    if os.name != 'nt':
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
