"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('phase39/additional-retained-active/XAIP_CORE/tests/test_v1900_rust_accelerator_learning_and_os.py').read()
if len(_retained_source) != 12469 or _archive_sha256(_retained_source).hexdigest() != 'b2faf59783dfb85b71c990c1297e3408e409a94f85eca064a1abf5246ec2d3ba':
    raise ImportError('Retained regression byte-integrity check failed')
exec(compile(_retained_source, __file__, 'exec'), globals())


def test_version_public_and_cli():
    """The active release advances; the archived v23 oracle stays byte-exact."""
    from xaip.cli import main
    assert __version__ == "24.0.1"
    for flag in ("--version", "-V"):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert main([flag]) == 0
        assert output.getvalue() == "ProjectX (XAIP_CORE) 24.0.1\n"
