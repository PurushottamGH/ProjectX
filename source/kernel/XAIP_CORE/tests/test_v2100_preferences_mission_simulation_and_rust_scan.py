"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v2100_preferences_mission_simulation_and_rust_scan.py').read()
if len(_retained_source) != 12927 or _archive_sha256(_retained_source).hexdigest() != 'b45da7e357cb55265a8374ddb5b7bbe6f72b1752d1e7aacefac1cc993d58c866':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
