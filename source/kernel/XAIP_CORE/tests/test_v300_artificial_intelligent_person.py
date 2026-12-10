"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v300_artificial_intelligent_person.py').read()
if len(_retained_source) != 36301 or _archive_sha256(_retained_source).hexdigest() != '60fa0ab8b8c86c0ec85683890ec72c8d5ec0688e4f51a7eb595e8df9e56dba7a':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
