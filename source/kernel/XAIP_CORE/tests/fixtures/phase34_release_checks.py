"""Reproducible local wheel construction and independent release validation.

Development utility only. Historical artifacts are never overwritten. The
isolated probe imports the built wheel with site packages and networking denied.
"""
import argparse
import base64
import configparser
import csv
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tomllib
import warnings
import zipfile

CORE = Path(__file__).resolve().parents[2]
WORKSPACE = CORE.parent
BASELINE = WORKSPACE / 'releases/v17.0.0-phase33/xaip_core-17.0.0-py3-none-any.whl'
BASELINE_SHA256 = 'fa2bc44f6496c941cffa3caef7341e693383eea970f2fa8512e3a2864632311c'


def _inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(WORKSPACE) or path == WORKSPACE:
        raise ValueError('release artifacts must stay inside ProjectX')
    return path


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _record_digest(data):
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')


def _dependency_name(requirement):
    name = []
    for character in requirement.strip():
        if character.isalnum() or character in '._-': name.append(character)
        else: break
    return ''.join(name).replace('_', '-').casefold()


def _runtime_requirements(metadata, project):
    optional = {name: {_dependency_name(value) for value in values}
                for name, values in project.get('optional-dependencies', {}).items()}
    runtime = []
    for requirement in metadata.get_all('Requires-Dist') or ():
        base, separator, marker = requirement.partition(';')
        marker = marker.strip()
        prefix = 'extra == '
        extra = marker[len(prefix):].strip('"\' ') if marker.startswith(prefix) else None
        if (not separator or extra not in optional
                or _dependency_name(base) not in optional[extra]):
            runtime.append(requirement)
    return runtime


def runtime_entries():
    entries = {}
    for path in sorted((CORE / 'src/xaip').rglob('*')):
        if path.is_file() and path.suffix in ('.py', '.json', '.dll', '.so', '.dylib'):
            if path.is_symlink():
                raise ValueError('runtime source must be an ordinary file')
            data = path.read_bytes()
            if path.suffix == '.py':
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    compile(data, str(path), 'exec')
            entries[path.relative_to(CORE / 'src').as_posix()] = data
    if not entries or sum(map(len, entries.values())) >= 12_000_000:
        raise ValueError('runtime source exceeds the software-core target')
    return entries


def verify_baseline():
    if BASELINE.is_file():
        data = BASELINE.read_bytes()
    else:
        import tarfile
        with tarfile.open(WORKSPACE / 'releases/HISTORICAL_WHEELS.tar.xz', 'r:xz') as archive:
            data = archive.extractfile(BASELINE.relative_to(WORKSPACE).as_posix()).read()
    if _digest(data) != BASELINE_SHA256:
        raise ValueError('original v17 release digest changed')
    return {'path': str(BASELINE), 'sha256': _digest(data), 'bytes': len(data)}


def build_wheel(destination):
    destination = _inside(destination)
    project = tomllib.loads((CORE / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    if project['name'] != 'xaip-core' or project['dependencies'] != []:
        raise ValueError('unexpected product identity or runtime dependencies')
    version = project['version']
    entries = runtime_entries()
    info = f'xaip_core-{version}.dist-info/'
    entries[info + 'METADATA'] = (
        f'Metadata-Version: 2.1\nName: xaip-core\nVersion: {version}\n'
        f'Summary: {project["description"]}\nRequires-Python: {project["requires-python"]}\n'
        'Description-Content-Type: text/markdown\n\n'
        + (CORE / 'README.md').read_text(encoding='utf-8')).encode('utf-8')
    entries[info + 'WHEEL'] = (b'Wheel-Version: 1.0\nGenerator: ProjectX stdlib release seal\n'
                              b'Root-Is-Purelib: true\nTag: py3-none-any\n')
    entries[info + 'entry_points.txt'] = ('[console_scripts]\n' + ''.join(
        f'{name} = {entry}\n' for name, entry in sorted(project['scripts'].items()))).encode('utf-8')
    entries[info + 'top_level.txt'] = b'xaip\n'
    record = io.StringIO(newline='')
    writer = csv.writer(record, lineterminator='\n')
    for name, data in sorted(entries.items()):
        writer.writerow([name, _record_digest(data), len(data)])
    writer.writerow([info + 'RECORD', '', ''])
    entries[info + 'RECORD'] = record.getvalue().encode('utf-8')
    content = io.BytesIO()
    with zipfile.ZipFile(content, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(entries.items()):
            entry = zipfile.ZipInfo(name, (2026, 11, 4, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data)
    data = content.getvalue()
    destination.mkdir(parents=True, exist_ok=True)
    wheel = destination / f'xaip_core-{version}-py3-none-any.whl'
    if wheel.exists():
        if wheel.read_bytes() != data:
            raise FileExistsError('refusing to overwrite a different release wheel')
    else:
        with wheel.open('xb') as stream:
            stream.write(data)
    return wheel


_PROBE = r'''
import contextlib, hashlib, importlib, io, json, socket, ssl, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
def denied(*args, **kwargs):
    raise AssertionError('isolated workspace probe attempted network access')
socket.socket = denied
socket.create_connection = denied
from xaip import XAIP, __version__
from xaip.cognition import local_proposer
assert not hasattr(local_proposer, 'LocalEndpointProposer')
scratch = Path(sys.argv[2])
scripts = json.loads(sys.argv[3])
brain = scratch / 'brain'
work = scratch / 'work'
work.mkdir()
(work / 'empty').mkdir()
(work / 'note.txt').write_bytes(b'owner evidence\n')
def tree(root):
    return ({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob('*') if p.is_file()},
            sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_dir()))
before = tree(work)
XAIP(34).init_brain_workspace(brain)
agent = XAIP.open_brain(brain)
state = agent.k.full_hash()
disk = tree(scratch)
plan = agent.projectx('Move note.txt into Notes.', root_dir=work, mode='plan')
assert plan['status'] == 'planned'
assert agent.k.full_hash() == state and tree(scratch) == disk
result = agent.projectx('Move note.txt into Notes.', root_dir=work)
assert result['status'] == 'completed' and result['tx_id']
assert (work / 'Notes/note.txt').read_bytes() == b'owner evidence\n'
agent = XAIP.open_brain(brain)
undo = agent.undo_computer_action(result['tx_id'])
assert undo['status'] == 'undone' and tree(work) == before
def invoke(name, arguments):
    module_name, attribute = scripts[name].split(':', 1)
    entry = importlib.import_module(module_name)
    for part in attribute.split('.'):
        entry = getattr(entry, part)
    assert callable(entry), 'console script target is not callable'
    old_argv = sys.argv
    output = io.StringIO()
    try:
        sys.argv = [name, *arguments]
        with contextlib.redirect_stdout(output):
            try:
                code = entry()
            except SystemExit as error:
                code = error.code
        assert code in (None, 0), 'console script invocation failed'
        return output.getvalue()
    finally:
        sys.argv = old_argv
console = {}
for name, target in scripts.items():
    help_text = invoke(name, ['--help'])
    assert 'usage:' in help_text.lower(), 'console script did not expose help'
    console[name] = {'target': target, 'help': True}
assert 'xaip' in console, 'required xaip console script is absent'
disk_before_cli = tree(scratch)
cli_plan = json.loads(invoke('xaip', ['projectx', 'Move note.txt into Notes.',
    '--brain-dir', str(brain), '--root-dir', str(work), '--plan']))
assert cli_plan['status'] == 'planned' and tree(scratch) == disk_before_cli
console['xaip']['projectx_plan'] = True
print(json.dumps({'version': __version__, 'no_site': bool(sys.flags.no_site),
    'native_task': True, 'restart_exact_undo': True, 'plan_nonmutating': True,
    'external_inference_denied': True, 'console_scripts': console}))
'''


def verify_wheel(wheel, *, standalone=False, scratch=None):
    wheel = _inside(wheel)
    expected_source = runtime_entries()
    project = tomllib.loads((CORE / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    expected_scripts = project['scripts']
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(
                    PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts
                    or '\\' in name or ':' in name for name in names):
                raise ValueError('invalid wheel entry paths')
            records = [name for name in names if name.endswith('.dist-info/RECORD')]
            if len(records) != 1:
                raise ValueError('wheel must have one RECORD')
            info = records[0].removesuffix('RECORD')
            metadata = BytesParser().parsebytes(archive.read(info + 'METADATA'))
            required_metadata = {'Name': project['name'], 'Version': project['version'],
                                 'Requires-Python': project['requires-python']}
            if (any(metadata.get_all(name) != [value] for name, value in required_metadata.items())
                    or _runtime_requirements(metadata, project)):
                raise ValueError('wheel identity/dependency metadata is invalid')
            version = metadata['Version']
            if info != f'xaip_core-{version}.dist-info/':
                raise ValueError('wheel version metadata disagrees')
            wheel_metadata = BytesParser().parsebytes(archive.read(info + 'WHEEL'))
            required_wheel = {'Wheel-Version': '1.0', 'Root-Is-Purelib': 'true', 'Tag': 'py3-none-any'}
            if any(wheel_metadata.get_all(name) != [value] for name, value in required_wheel.items()):
                raise ValueError('wheel platform metadata does not match the pure Python distribution')
            entry_points = configparser.ConfigParser(interpolation=None, strict=True)
            entry_points.optionxform = str
            try:
                entry_points.read_string(archive.read(info + 'entry_points.txt').decode('utf-8'))
                valid_scripts = (entry_points.sections() == ['console_scripts'] and not entry_points.defaults()
                                 and dict(entry_points['console_scripts']) == expected_scripts)
            except (configparser.Error, KeyError, UnicodeError) as error:
                raise ValueError('invalid wheel console script entry points') from error
            if not valid_scripts:
                raise ValueError('wheel console script entry points differ from project configuration')
            allowed = set(expected_source) | {info + name for name in (
                'METADATA', 'WHEEL', 'entry_points.txt', 'top_level.txt', 'RECORD')}
            if set(names) != allowed:
                raise ValueError('wheel runtime inventory differs from source')
            rows = list(csv.reader(io.StringIO(archive.read(records[0]).decode('utf-8'))))
            if (any(len(row) != 3 for row in rows) or len(rows) != len(names)
                    or {row[0] for row in rows} != set(names)):
                raise ValueError('wheel RECORD inventory is incomplete')
            for name, digest, size in rows:
                if name == records[0]:
                    if digest or size:
                        raise ValueError('RECORD must not self-sign')
                    continue
                data = archive.read(name)
                if digest != _record_digest(data) or str(len(data)) != size:
                    raise ValueError('wheel RECORD checksum mismatch: ' + name)
            if any(archive.read(name) != data for name, data in expected_source.items()):
                raise ValueError('wheel source does not match active source')
    except (zipfile.BadZipFile, KeyError, UnicodeError, csv.Error) as error:
        raise ValueError('invalid wheel archive') from error
    result = {'path': str(wheel), 'version': version, 'sha256': _digest(wheel.read_bytes()),
        'bytes': wheel.stat().st_size, 'record_entries': len(rows),
        'source_resource_files': len(expected_source), 'source_bytes': sum(map(len, expected_source.values())),
        'runtime_dependencies': [], 'record_verified': True, 'source_matches': True,
        'entry_points_verified': True, 'console_scripts': expected_scripts}
    if standalone:
        if scratch is None:
            raise ValueError('standalone probe needs an explicit ProjectX scratch directory')
        scratch = _inside(scratch)
        scratch.mkdir(parents=True, exist_ok=False)
        temporary = scratch / 'temp'
        temporary.mkdir()
        installation = scratch / 'install'
        installation.mkdir()
        # Place the verified wheel inside its own install directory so zipimport's
        # protected engine root stays separate from the owner work fixture.
        installed = installation / wheel.name
        installed.write_bytes(wheel.read_bytes())
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0',
            PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', TEMP=str(temporary), TMP=str(temporary))
        process = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', _PROBE,
            str(installed), str(scratch), json.dumps(expected_scripts, sort_keys=True)], cwd=scratch, env=env, capture_output=True,
            text=True, timeout=60)
        if process.returncode:
            raise ValueError('standalone wheel probe failed: ' + process.stderr[-6000:])
        result['standalone'] = json.loads(process.stdout)
        result['standalone']['import_mode'] = 'verified wheel zipimport from isolated install directory'
        if result['standalone']['version'] != version:
            raise ValueError('imported version differs from wheel metadata')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'verify', 'baseline'))
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--wheel', type=Path)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args(argv)
    if args.mode == 'baseline':
        result = verify_baseline()
    else:
        if args.mode == 'build':
            if args.destination is None:
                parser.error('build requires --destination')
            wheel = build_wheel(args.destination)
        else:
            if args.wheel is None:
                parser.error('verify requires --wheel')
            wheel = args.wheel
        result = verify_wheel(wheel, standalone=args.scratch is not None, scratch=args.scratch)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
