"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v1100_deep_code_learning_bottomup_synthesis_and_knowledge.py').read()
if len(_retained_source) != 36204 or _archive_sha256(_retained_source).hexdigest() != '9937bcdcb5ce36e9bb89220ffd6217033084a620d39098452068205eced61300':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
