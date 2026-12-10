"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v1700_mission_planner_web_mind_and_endpoint_proposer.py').read()
if len(_retained_source) != 14948 or _archive_sha256(_retained_source).hexdigest() != '6c1cfb5d574212f37afe5d6e216a0b8c95f4088f266eeaf71591676d209e840f':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
