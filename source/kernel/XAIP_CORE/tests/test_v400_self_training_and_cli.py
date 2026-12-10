"""Execute every byte-preserved retained regression from Phase 39 evidence."""
from hashlib import sha256 as _archive_sha256
from pathlib import Path as _ArchivePath
import tarfile as _archive_tarfile
with _archive_tarfile.open(_ArchivePath(__file__).resolve().parents[2] / 'releases/PHASE39_EVIDENCE.tar.xz', 'r:xz') as _archive:
    _retained_source = _archive.extractfile('XAIP_CORE/tests/test_v400_self_training_and_cli.py').read()
if len(_retained_source) != 67763 or _archive_sha256(_retained_source).hexdigest() != 'b13db133af6c858aa8f2fc69c8c181e703a453b2b4b0acb5ebf00705e14c1e2f':
    raise ImportError('Retained regression byte-integrity check failed')
# Keep the original retained fixture bytes intact. The isolated package probe
# imports the same exact package from one ZIP, avoiding ninety physical copies.
_effective_source = _retained_source.decode('utf-8')
_old_install = '''    shutil.copytree(Path(xaip.__file__).parent, installed / "xaip")'''
_zip_install = '''    import zipfile
    archive_path = installed / "xaip-source.zip"
    source_root = Path(xaip.__file__).parent
    source_files = {path.relative_to(source_root).as_posix(): path.read_bytes()
                    for path in source_root.rglob("*") if path.is_file()}
    assert source_files and not any("__pycache__" in name or name.endswith(".pyc") for name in source_files)
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(source_files.items()):
            archive.writestr("xaip/" + name, data)
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {"xaip/" + name for name in source_files}
        assert all(archive.read("xaip/" + name) == data for name, data in source_files.items())'''
assert _effective_source.count(_old_install) == 1
_effective_source = _effective_source.replace(_old_install, _zip_install)
_old_pythonpath = 'PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(installed))'
assert _effective_source.count(_old_pythonpath) == 1
_effective_source = _effective_source.replace(_old_pythonpath, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(archive_path))')
exec(compile(_effective_source, __file__, 'exec'), globals())
