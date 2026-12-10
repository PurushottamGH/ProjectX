"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v1400_imperative_schemas_relational_sql_and_dataflow.py').read()
if len(_retained_source) != 39350 or _archive_sha256(_retained_source).hexdigest() != 'bde2990787ec3ca3a517fade74d25c12891da7b325da35c3a9135a8169af65b6':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())
