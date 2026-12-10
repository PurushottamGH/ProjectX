"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v600_zero_goal_and_counterfactual_engineer.py').read()
if len(_retained_source) != 61819 or _archive_sha256(_retained_source).hexdigest() != '0105eb63aa0baf0e36f8cf9b8bbfa6d65aba7751714be6a8cf9fddfb23559ce4':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
