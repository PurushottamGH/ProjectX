"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v1500_system1_airlock_distillation_and_brain_cycle.py').read()
if len(_retained_source) != 26516 or _archive_sha256(_retained_source).hexdigest() != '60debb3b6e29f41bb9152cf1417b1838cc3b7d8696f2813d10b7fa7497ead3b4':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
