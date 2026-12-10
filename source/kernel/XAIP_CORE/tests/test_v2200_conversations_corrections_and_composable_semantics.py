"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/retained-active/XAIP_CORE/tests/test_v2200_conversations_corrections_and_composable_semantics.py').read()
if len(_retained_source) != 161755 or _archive_sha256(_retained_source).hexdigest() != '8e6d617fe5cb6602896cdc29c8ebdff41a1f3992e445ccb99961348c5d73052b':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
