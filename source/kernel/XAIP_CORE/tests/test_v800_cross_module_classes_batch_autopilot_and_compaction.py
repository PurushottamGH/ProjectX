"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v800_cross_module_classes_batch_autopilot_and_compaction.py').read()
if len(_retained_source) != 83581 or _archive_sha256(_retained_source).hexdigest() != 'eabb4c347a5d3d4e5ebc0726e034d31c49008b73baf7efe19237d9ea15bd79d3':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
