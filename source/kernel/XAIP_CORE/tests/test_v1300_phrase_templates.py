"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v1300_phrase_templates.py').read()
if len(_retained_source) != 17450 or _archive_sha256(_retained_source).hexdigest() != 'c66bbbf69456478b17d5534ee51e81dcb42af2464eef6b665233e6e784807ae8':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
