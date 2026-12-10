"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v700_classes_repair_plans_and_memory_search.py').read()
if len(_retained_source) != 77647 or _archive_sha256(_retained_source).hexdigest() != '6136961f52505be3a62ffcf649dbbeb70cab72413df04f90d3fe8757991cf23c':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
