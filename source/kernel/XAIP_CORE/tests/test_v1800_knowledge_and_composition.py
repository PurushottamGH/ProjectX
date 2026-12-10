"""Load the byte-preserved Phase 34 test module from the release archive."""
from hashlib import sha256 as _sha256
from pathlib import Path as _Path
import tarfile as _tarfile

_ARCHIVE = _Path(__file__).resolve().parents[2] / "releases" / "PHASE37_EVIDENCE.tar.xz"
_MEMBER = "XAIP_CORE/tests/test_v1800_knowledge_and_composition.py"
with _tarfile.open(_ARCHIVE, "r:xz") as _archive:
    _source = _archive.extractfile(_MEMBER).read()
if (len(_source) != 552752
        or _sha256(_source).hexdigest() != "cc5bee8a08da9160cc3278aa7630dfaabc7c7bc37fc9bdef29437d63556b54da"):
    raise ImportError("archived Phase 34 test module failed its byte-integrity check")
exec(compile(_source, __file__, "exec"), globals())
