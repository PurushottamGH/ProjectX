"""Exact-byte cold research artifacts; stdlib only, never opens brain keys.

Callers select finalized inactive disposable brains and retain live/rollback state.
Immutable manifests are the index. Unpublished staging is retained and counted;
it is never authority for eviction. Runtime authentication remains independent.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import stat
import time
from typing import Iterable
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NAMES = ('brain.json', 'BRAIN_STATUS.md', 'inbox_state.json')
MAX_BRAINS = 16
MAX_RAW = 32 * 1024 * 1024
BLOCK = 64 * 1024
MAX_MANIFEST = 64 * 1024


class ArtifactStoreError(ValueError):
    def __init__(self, code, details=''):
        self.code = code
        self.details = str(details)
        super().__init__(code + (': ' + self.details if details else ''))


def _identity(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino]


def _digest(path):
    if path.name == '.brain-key':
        raise ArtifactStoreError('key_read_prohibited')
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(BLOCK), b''):
            result.update(block)
    return result.hexdigest()


def _ordinary(path, directory=False):
    s = path.lstat()
    if stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
        raise ArtifactStoreError('unsafe_link')
    if directory:
        if not stat.S_ISDIR(s.st_mode): raise ArtifactStoreError('expected_directory')
    elif not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise ArtifactStoreError('unsafe_file_or_hardlink')
    return s


class ResearchArtifactStore:
    def __init__(self, resource_root: Path | str, max_bytes: int = 268435456):
        raw = Path(resource_root)
        if '..' in raw.parts: raise ArtifactStoreError('traversal')
        self.root = raw.absolute()
        if self.root == PROJECT_ROOT or not self.root.is_relative_to(PROJECT_ROOT):
            raise ArtifactStoreError('outside_ProjectX')
        if type(max_bytes) is not int or not 0 < max_bytes <= 268435456:
            raise ArtifactStoreError('invalid_quota')
        self.max_bytes = max_bytes
        self._check_path(self.root, directory=True)
        self._root_identity = _identity(self.root)
        self.directory = self.root / '.phase34-artifacts'
        self.maintenance_seconds = 0.0
        self.last_report = {}
        self._peak = 0
        self._reserved_peak = 0
        self._depth = 0
        self._active = {}
        self._helper_sha256 = _digest(Path(__file__))

    def _check_path(self, path, *, directory=False, absent=False):
        if '..' in path.parts or not path.is_relative_to(PROJECT_ROOT):
            raise ArtifactStoreError('unsafe_path')
        chain = [PROJECT_ROOT]
        current = PROJECT_ROOT
        for part in path.relative_to(PROJECT_ROOT).parts:
            current = current / part; chain.append(current)
        for current in chain[:-1]: _ordinary(current, directory=True)
        if not path.exists() and not path.is_symlink() and absent: return None
        return _ordinary(path, directory=directory)

    def _check_root(self):
        self._check_path(self.root, directory=True)
        if _identity(self.root) != self._root_identity:
            raise ArtifactStoreError('resource_root_identity_changed')

    def _storage_bytes(self):
        self._check_root()
        total = 0
        for directory, dirs, names in os.walk(self.root, followlinks=False):
            for name in dirs: _ordinary(Path(directory, name), directory=True)
            for name in names: total += _ordinary(Path(directory, name)).st_size
        self._peak = max(self._peak, total)
        return total

    def _capacity(self, additional=0):
        total = self._storage_bytes()
        if total + additional > self.max_bytes:
            raise ArtifactStoreError('quota_exceeded', 'same-root staging/materialization headroom unavailable')
        self._reserved_peak = max(self._reserved_peak, total + additional)

    def _write(self, stream, data):
        if not data: return
        self._capacity(len(data))
        stream.write(data)
        stream.flush()
        self._storage_bytes()

    @contextlib.contextmanager
    def _locked(self):
        if self._depth:
            self._depth += 1
            try: yield
            finally: self._depth -= 1
            return
        self._capacity()
        if self.directory.exists(): self._check_path(self.directory, directory=True)
        else: self.directory.mkdir()
        path = self.directory / '.lock'
        self._check_path(path, absent=True)
        with path.open('a+b') as handle:
            if handle.tell() == 0:
                self._write(handle, b'\0'); os.fsync(handle.fileno())
            handle.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ArtifactStoreError('store_busy') from error
            self._depth = 1
            try: yield
            finally:
                self._depth = 0; handle.seek(0)
                if os.name == 'nt': msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else: fcntl.flock(handle, fcntl.LOCK_UN)

    def _brain(self, value):
        raw = Path(value)
        if '..' in raw.parts: raise ArtifactStoreError('traversal')
        path = raw.absolute() if raw.is_absolute() else self.root / raw
        if not path.is_relative_to(self.root) or path.is_relative_to(self.directory) or path.name != 'local-brain':
            raise ArtifactStoreError('outside_disposable_brain')
        self._check_path(path, directory=True)
        marker = path.parent / '.phase34-disposable.json'
        self._check_path(marker)
        if marker.stat().st_size > MAX_MANIFEST: raise ArtifactStoreError('invalid_disposable_marker')
        try: data = json.loads(marker.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError) as error: raise ArtifactStoreError('invalid_disposable_marker') from error
        if not isinstance(data, dict) or data.get('schema') != 'phase34-disposable-1':
            raise ArtifactStoreError('invalid_disposable_marker')
        self._check_path(path / '.brain-key')  # stat only: no contents or key digest
        for child in path.iterdir():
            self._check_path(child, directory=child.is_dir())
        return path

    def _relative(self, value):
        if not isinstance(value, str) or not value or '\\' in value or ':' in value:
            raise ArtifactStoreError('invalid_manifest_path')
        relative = PurePosixPath(value)
        if relative.is_absolute() or any(p in {'.', '..'} for p in relative.parts):
            raise ArtifactStoreError('invalid_manifest_path')
        path = self.root.joinpath(*relative.parts)
        if not path.is_relative_to(self.root): raise ArtifactStoreError('invalid_manifest_path')
        return path

    def _descriptor(self, path):
        admitted = []
        raw = 0
        for name in NAMES:
            file = path / name
            if file.exists():
                s = self._check_path(file); raw += s.st_size
                if raw > MAX_RAW: raise ArtifactStoreError('raw_group_bound_exceeded')
                admitted.append((name, s))
        files = []
        for name, s in admitted:
            file = path / name
            checksum = _digest(file)
            after = file.stat()
            signature = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
            if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise ArtifactStoreError('changed_during_read')
            files.append({'name': name, 'size': s.st_size, 'sha256': checksum,
                          'mtime_ns': s.st_mtime_ns, 'identity': [s.st_dev, s.st_ino]})
        if not any(f['name'] == 'brain.json' for f in files):
            raise ArtifactStoreError('missing_unrepresented_brain')
        return {'path': path.relative_to(self.root).as_posix(), 'identity': _identity(path),
                'fixture_identity': _identity(path.parent),
                'marker_sha256': _digest(path.parent / '.phase34-disposable.json'), 'files': files}

    def _validate(self, manifest):
        if not isinstance(manifest, dict) or manifest.get('schema') != 'phase34-exact-xz-1':
            raise ArtifactStoreError('invalid_manifest')
        if (manifest.get('resource_identity') != self._root_identity or
                manifest.get('resource_path') != self.root.relative_to(PROJECT_ROOT).as_posix()):
            raise ArtifactStoreError('resource_identity_mismatch')
        if manifest.get('helper_sha256') != self._helper_sha256:
            raise ArtifactStoreError('helper_source_binding_mismatch')
        object_name = manifest.get('archive')
        if not isinstance(object_name, str) or len(object_name) != 35 or not object_name.endswith('.xz'):
            raise ArtifactStoreError('invalid_archive_name')
        try: int(object_name[:-3], 16)
        except ValueError as error: raise ArtifactStoreError('invalid_archive_name') from error
        brains = manifest.get('brains')
        if not isinstance(brains, list) or not 1 <= len(brains) <= MAX_BRAINS:
            raise ArtifactStoreError('invalid_manifest_members')
        offset = 0; seen = set()
        for brain in brains:
            if not isinstance(brain, dict): raise ArtifactStoreError('invalid_manifest_brain')
            path = self._brain(self._relative(brain['path']))
            if str(path) in seen: raise ArtifactStoreError('duplicate_manifest_brain')
            seen.add(str(path))
            if _identity(path) != brain.get('identity') or _identity(path.parent) != brain.get('fixture_identity'):
                raise ArtifactStoreError('brain_root_identity_mismatch')
            if _digest(path.parent / '.phase34-disposable.json') != brain.get('marker_sha256'):
                raise ArtifactStoreError('disposable_marker_changed')
            files = brain.get('files')
            if not isinstance(files, list) or not 1 <= len(files) <= len(NAMES):
                raise ArtifactStoreError('invalid_manifest_files')
            names = set()
            for file in files:
                if not isinstance(file, dict): raise ArtifactStoreError('invalid_manifest_file')
                name = file.get('name')
                if name not in NAMES or name in names: raise ArtifactStoreError('invalid_manifest_file_name')
                names.add(name)
                if (type(file.get('size')) is not int or file['size'] < 0 or
                        type(file.get('offset')) is not int or file['offset'] != offset or
                        type(file.get('mtime_ns')) is not int or file['mtime_ns'] < 0):
                    raise ArtifactStoreError('invalid_manifest_range')
                identity = file.get('identity')
                if not isinstance(identity, list) or len(identity) != 2 or any(type(x) is not int or x < 0 for x in identity):
                    raise ArtifactStoreError('invalid_manifest_file_identity')
                checksum = file.get('sha256')
                if not isinstance(checksum, str) or len(checksum) != 64:
                    raise ArtifactStoreError('invalid_manifest_checksum')
                try: int(checksum, 16)
                except ValueError as error: raise ArtifactStoreError('invalid_manifest_checksum') from error
                offset += file['size']
            if 'brain.json' not in names: raise ArtifactStoreError('invalid_manifest_brain')
        if offset > MAX_RAW or type(manifest.get('raw_bytes')) is not int or offset != manifest['raw_bytes']:
            raise ArtifactStoreError('invalid_manifest_raw_bound')
        return self.directory / object_name

    def _lookup(self, path):
        found = None
        for file in sorted(self.directory.glob('*.json')):
            self._check_path(file)
            if file.stat().st_size > MAX_MANIFEST: raise ArtifactStoreError('oversized_manifest')
            try:
                manifest = json.loads(file.read_text(encoding='utf-8'))
                self._validate(manifest)
            except (KeyError, TypeError, UnicodeError, ValueError) as error:
                if isinstance(error, ArtifactStoreError): raise
                raise ArtifactStoreError('invalid_manifest') from error
            for brain in manifest['brains']:
                if self._relative(brain['path']) == path:
                    if found is not None: raise ArtifactStoreError('duplicate_archive_reference')
                    found = (manifest, brain)
        return found

    def _chunks(self, path, expected):
        self._check_path(path)
        if path.stat().st_size > MAX_RAW + 1024 * 1024:
            raise ArtifactStoreError('archive_bound_exceeded')
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=128 * 1024 * 1024)
        total = 0
        with path.open('rb') as source:
            while True:
                data = source.read(BLOCK) if decoder.needs_input else b''
                if decoder.needs_input and not data: raise ArtifactStoreError('truncated_archive')
                try: block = decoder.decompress(data, max_length=BLOCK)
                except lzma.LZMAError as error: raise ArtifactStoreError('corrupt_archive') from error
                total += len(block)
                if total > expected: raise ArtifactStoreError('archive_output_bound_exceeded')
                if block: yield block
                if decoder.eof:
                    if decoder.unused_data or source.read(1) or total != expected:
                        raise ArtifactStoreError('archive_length_or_trailing_data')
                    return

    def _walk(self, manifest, archive, visitor):
        chunks = iter(self._chunks(archive, manifest['raw_bytes']))
        buffer = b''
        for brain in manifest['brains']:
            for file in brain['files']:
                remaining = file['size']; checksum = hashlib.sha256()
                with visitor(brain, file) as sink:
                    while remaining:
                        if not buffer:
                            try: buffer = next(chunks)
                            except StopIteration as error: raise ArtifactStoreError('truncated_member') from error
                        amount = min(remaining, len(buffer)); block, buffer = buffer[:amount], buffer[amount:]
                        remaining -= amount; checksum.update(block)
                        sink(block)
                    if checksum.hexdigest() != file['sha256']:
                        raise ArtifactStoreError('member_checksum_mismatch')
        if buffer: raise ArtifactStoreError('extra_member_bytes')
        if next(chunks, None) is not None: raise ArtifactStoreError('extra_archive_bytes')

    def _verify(self, manifest, archive, *, compare=False):
        self._check_path(archive)
        if _digest(archive) != manifest.get('archive_sha256'):
            raise ArtifactStoreError('archive_checksum_mismatch')
        @contextlib.contextmanager
        def visitor(brain, file):
            if not compare:
                yield lambda block: None
                return
            path = self._relative(brain['path']) / file['name']
            self._check_path(path)
            with path.open('rb') as source:
                def check(block):
                    if source.read(len(block)) != block: raise ArtifactStoreError('changed_before_publication')
                yield check
                if source.read(1): raise ArtifactStoreError('changed_before_publication')
        self._walk(manifest, archive, visitor)

    def _brain_identity(self, brain):
        path = self._brain(self._relative(brain['path']))
        if _identity(path) != brain['identity'] or _identity(path.parent) != brain['fixture_identity']:
            raise ArtifactStoreError('brain_root_identity_mismatch')
        if _digest(path.parent / '.phase34-disposable.json') != brain['marker_sha256']:
            raise ArtifactStoreError('disposable_marker_changed')
        return path

    def _file_matches(self, target, file, *, expected_signature=None):
        s = self._check_path(target)
        signature = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        if expected_signature is not None and signature != expected_signature:
            raise ArtifactStoreError('unexpected_represented_file_identity')
        if s.st_size != file['size'] or _digest(target) != file['sha256']:
            raise ArtifactStoreError('changed_represented_file')
        after = target.stat()
        if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ArtifactStoreError('changed_during_verification')

    @staticmethod
    def _original_signature(file):
        return (*file['identity'], file['size'], file['mtime_ns'])

    def _present_matches(self, brain, *, original_identity=False):
        path = self._brain_identity(brain)
        for file in brain['files']:
            target = path / file['name']
            if not target.exists(): continue
            self._file_matches(target, file,
                expected_signature=self._original_signature(file) if original_identity else None)

    def _publish(self, source, target):
        self._check_path(source)
        self._check_path(target, absent=True)
        if target.exists(): raise ArtifactStoreError('unexpected_publication_target')
        # Windows rename refuses an existing destination; the store lock serializes writers.
        os.rename(source, target)

    def _evict(self, brain, only=None):
        # Byte equality alone cannot authorize removal of an owner's replacement.
        # Warm restored files without current-context ownership remain preserved.
        self._present_matches(brain, original_identity=True)
        evicted = 0
        for file in brain['files']:
            if only is not None and file['name'] not in only: continue
            self._brain_identity(brain)
            path = self._relative(brain['path']) / file['name']
            if path.exists():
                self._file_matches(path, file, expected_signature=self._original_signature(file))
                path.unlink(); evicted += file['size']
        return evicted

    def _archive_group(self, brains, report):
        offset = 0
        for brain in brains:
            for file in brain['files']: file['offset'] = offset; offset += file['size']
        name = uuid.uuid4().hex
        stage = self.directory / ('.stage-' + name + '.xz')
        metadata = self.directory / ('.stage-' + name + '.meta')
        manifest = {'schema': 'phase34-exact-xz-1', 'resource_identity': self._root_identity,
                    'resource_path': self.root.relative_to(PROJECT_ROOT).as_posix(),
                    'helper_sha256': self._helper_sha256, 'archive': name + '.xz',
                    'raw_bytes': offset, 'brains': brains}
        compressor = lzma.LZMACompressor(format=lzma.FORMAT_XZ, check=lzma.CHECK_SHA256,
            filters=[{'id': lzma.FILTER_LZMA2, 'preset': 6, 'dict_size': 8 * 1024 * 1024}])
        with stage.open('xb') as sink:
            for brain in brains:
                for file in brain['files']:
                    path = self._relative(brain['path']) / file['name']
                    self._check_path(path)
                    with path.open('rb') as source:
                        remaining = file['size']
                        while remaining:
                            block = source.read(min(BLOCK, remaining))
                            if not block: raise ArtifactStoreError('changed_during_archive')
                            remaining -= len(block); self._write(sink, compressor.compress(block))
                        if source.read(1): raise ArtifactStoreError('changed_during_archive')
            self._write(sink, compressor.flush()); os.fsync(sink.fileno())
        manifest['archive_sha256'] = _digest(stage)
        raw = (json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
        if len(raw) > MAX_MANIFEST: raise ArtifactStoreError('oversized_manifest')
        with metadata.open('xb') as sink:
            self._write(sink, raw); os.fsync(sink.fileno())
        archive = self._validate(manifest)
        self._verify(manifest, stage, compare=True)
        self._publish(stage, archive)
        self._publish(metadata, self.directory / (name + '.json'))
        # Revalidate durable index/archive and all originals before any byte removal.
        published = json.loads((self.directory / (name + '.json')).read_text(encoding='utf-8'))
        self._validate(published); self._verify(published, archive, compare=True)
        for brain in brains: self._present_matches(brain, original_identity=True)
        for brain in brains:
            report['evicted_bytes'] += self._evict(brain)
            report['archived_brains'].append(brain['path'])

    def _finish(self, report, started):
        try: report['storage_bytes'] = self._storage_bytes()
        except (OSError, ArtifactStoreError): report['storage_bytes'] = None
        report['peak_storage_bytes'] = self._peak
        report['reserved_peak_storage_bytes'] = self._reserved_peak
        report['retained_staging'] = sorted(p.name for p in self.directory.glob('.stage-*'))
        elapsed = time.perf_counter() - started
        self.maintenance_seconds += elapsed
        report['maintenance_seconds'] = elapsed
        self.last_report = report

    def archive_brains(self, brain_dirs: Iterable[Path | str], keep: Iterable[Path | str] = ()) -> dict:
        started = time.perf_counter(); self._peak = self._reserved_peak = 0
        report = {'status': 'complete', 'archived_brains': [], 'refusals': [], 'evicted_bytes': 0}
        try:
            with self._locked():
                kept = {self._brain(value) for value in keep}
                paths = list(dict.fromkeys(self._brain(value) for value in brain_dirs))
                group = []; raw = 0
                for path in paths:
                    if path in kept: continue
                    if self._active.get(path): raise ArtifactStoreError('active_materialization')
                    existing = self._lookup(path)
                    if existing:
                        manifest, descriptor = existing
                        self._verify(manifest, self._validate(manifest))
                        report['evicted_bytes'] += self._evict(descriptor)
                        report['archived_brains'].append(descriptor['path'])
                        continue
                    descriptor = self._descriptor(path)
                    size = sum(file['size'] for file in descriptor['files'])
                    if size > MAX_RAW: raise ArtifactStoreError('raw_group_bound_exceeded')
                    if group and (len(group) == MAX_BRAINS or raw + size > MAX_RAW):
                        self._archive_group(group, report); group = []; raw = 0
                    group.append(descriptor); raw += size
                if group: self._archive_group(group, report)
        except (ArtifactStoreError, OSError, ValueError) as error:
            report['status'] = 'refused'
            report['refusals'].append({'code': getattr(error, 'code', 'storage_io_error'), 'details': str(error)})
        except (KeyboardInterrupt, SystemExit):
            report['status'] = 'refused'
            report['refusals'].append({'code': 'interrupted', 'details': 'originals or verified representation retained'})
            raise
        finally: self._finish(report, started)
        return report

    @contextlib.contextmanager
    def materialized(self, brain_dir: Path | str):
        started = time.perf_counter(); self._peak = self._reserved_peak = 0
        report = {'status': 'complete', 'changed_preserved': [], 'evicted_bytes': 0, 'refusals': []}
        restored = []; descriptor = None; path = None; elapsed_before_body = 0.0
        try:
            with self._locked():
                path = self._brain(brain_dir); found = self._lookup(path)
                if found:
                    manifest, descriptor = found
                    self._present_matches(descriptor)
                    archive = self._validate(manifest); self._verify(manifest, archive)
                    missing = [f for f in descriptor['files'] if not (path / f['name']).exists()]
                    self._capacity(sum(f['size'] for f in missing))
                    missing_names = {f['name'] for f in missing}
                    @contextlib.contextmanager
                    def visitor(brain, file):
                        if brain['path'] != descriptor['path'] or file['name'] not in missing_names:
                            yield lambda block: None
                            return
                        temp = self.directory / ('.stage-restore-' + uuid.uuid4().hex)
                        with temp.open('xb') as sink:
                            yield lambda block: self._write(sink, block)
                            sink.flush(); os.fsync(sink.fileno())
                        target = path / file['name']
                        os.utime(temp, ns=(file['mtime_ns'], file['mtime_ns']))
                        self._publish(temp, target)
                        s = target.stat()
                        restored.append((file['name'], (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)))
                    self._walk(manifest, archive, visitor)
                self._active[path] = self._active.get(path, 0) + 1
                elapsed_before_body = time.perf_counter() - started
                try: yield path
                finally:
                    started = time.perf_counter()
                    self._active[path] -= 1
                    for name, signature in restored:
                        file = next(f for f in descriptor['files'] if f['name'] == name)
                        target = path / name
                        try:
                            self._brain_identity(descriptor)
                            self._file_matches(target, file, expected_signature=signature)
                            target.unlink(); report['evicted_bytes'] += file['size']
                        except (OSError, ArtifactStoreError):
                            report['changed_preserved'].append(target.relative_to(self.root).as_posix())
        except (OSError, ArtifactStoreError) as error:
            report['status'] = 'refused'
            report['refusals'].append({'code': getattr(error, 'code', 'materialization_io_error'), 'details': str(error)})
            if isinstance(error, ArtifactStoreError): raise
            raise ArtifactStoreError('materialization_io_error', str(error)) from error
        except (KeyboardInterrupt, SystemExit):
            report['status'] = 'refused'
            report['refusals'].append({'code': 'interrupted', 'details': 'originals or verified representation retained'})
            raise
        finally:
            self._finish(report, started)
            self.maintenance_seconds += elapsed_before_body
            report['maintenance_seconds'] += elapsed_before_body
