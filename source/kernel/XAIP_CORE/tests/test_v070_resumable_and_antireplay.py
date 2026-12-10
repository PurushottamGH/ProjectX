"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v070_resumable_and_antireplay.py').read()
if len(_retained_source) != 27553 or _archive_sha256(_retained_source).hexdigest() != '9ebe1dcfa578745625df53bddc35015ac36d9eb609d794eebe47175292f0b498':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
