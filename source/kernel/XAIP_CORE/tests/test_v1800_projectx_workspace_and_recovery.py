"""Load the byte-preserved retained regressions from Phase 38 evidence."""
from hashlib import sha256 as _sha256
from pathlib import Path as _Path
import tarfile as _tarfile

_ARCHIVE = _Path(__file__).resolve().parents[2] / "releases" / "PHASE38_EVIDENCE.tar.xz"
_MEMBER = "XAIP_CORE/tests/test_v1800_projectx_workspace_and_recovery.py"
with _tarfile.open(_ARCHIVE, "r:xz") as _archive:
    _source = _archive.extractfile(_MEMBER).read()
if len(_source) != 321233 or _sha256(_source).hexdigest() != "6eb7958b9f2bdf9c10664440da945b453273a70ffa92188334d39adce43c2e61":
    raise ImportError("archived retained regression module failed its byte-integrity check")
exec(compile(_source, __file__, "exec"), globals())
