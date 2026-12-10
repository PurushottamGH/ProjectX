"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v120_tool_invention_and_reuse.py').read()
if len(_retained_source) != 27986 or _archive_sha256(_retained_source).hexdigest() != 'dbc935e3b7cd958d7af31227ffd19019a100c0c805064890ac3e7d8916ab6ef2':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
