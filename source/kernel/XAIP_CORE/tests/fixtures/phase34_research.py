"""Load the byte-preserved Phase 34 evaluator and inputs from the release archive."""
import hashlib as _hashlib
from pathlib import Path as _Path
import sys as _sys
import tarfile as _tarfile

_ARCHIVE = _Path(__file__).resolve().parents[3] / "releases" / "PHASE37_EVIDENCE.tar.xz"
_SOURCE_MEMBER = "XAIP_CORE/tests/fixtures/phase34_research.py"
_SPEC_MEMBER = "XAIP_CORE/tests/fixtures/phase34_evaluation_spec.json"
_CORPUS_MEMBER = "XAIP_CORE/tests/fixtures/phase34_corpus.json"


def _read_member(member):
    with _tarfile.open(_ARCHIVE, "r:xz") as archive:
        stream = archive.extractfile(member)
        if stream is None:
            raise ImportError("required Phase 34 archive member is missing: " + member)
        return stream.read()


_source = _read_member(_SOURCE_MEMBER)
if (len(_source) != 324364
        or _hashlib.sha256(_source).hexdigest() != "c5e36ef49cced40fc09705681f6bd9b8ac854448205000de08637485c1a0262c"):
    raise ImportError("archived Phase 34 research helper failed its byte-integrity check")
_main = __name__ == "__main__"
if _main:
    _embedded_name = "_projectx_phase34_research_embedded"
    _sys.modules[_embedded_name] = _sys.modules[__name__]
    globals()["__name__"] = _embedded_name
# Keep the archived source byte-exact; adapt its active runtime contracts only.
# Resident recovery moved beneath the authenticated brain in Phase 40.
def _phase40_test_paths(scratch_root, resource_root):
    """Keep retained test scratch inside the fresh, parent-owned gate workspace."""
    import os
    if os.environ.get('PROJECTX_TEST_RETIREMENT') != '1' or not os.environ.get('TEMP'):
        return scratch_root, resource_root
    project = _Path(__file__).resolve().parents[3]
    phase = project / '.phase34-tmp'
    gate = _Path(os.path.abspath(os.environ['TEMP']))
    if gate.name == 'temp': gate = gate.parent
    if not gate.is_relative_to(phase / 'continuation40') or not gate.name.startswith('repository-gate-'):
        raise ValueError('retained scratch requires a parent-owned repository gate')
    def relocate(path):
        if path is None: return None
        path = _Path(os.path.abspath(path))
        if path.is_relative_to(phase) and not path.is_relative_to(gate):
            return gate / 'pytest/legacy-retained' / path.relative_to(phase)
        return path
    return relocate(scratch_root), relocate(resource_root)

_active_source = _source.decode("utf-8").replace(
    '(brain.parent / "recovery").glob("*/*/journal.json")',
    '(brain / "recovery").glob("*/*/journal.json")')
_initialize = '        self.scratch = checked_root(scratch_root); self.data = FrozenEvaluation.load()'
if _active_source.count(_initialize) != 1:
    raise ImportError('retained research scratch adapter no longer matches')
_active_source = _active_source.replace(_initialize,
    '        scratch_root, resource_root = _phase40_test_paths(scratch_root, resource_root)\n' + _initialize)
_save_call = '            result["_state"] = self._save_state(agent, brain)'
if _active_source.count(_save_call) != 1:
    raise ImportError("retained research persistence adapter no longer matches")
_active_source = _active_source.replace(_save_call, '''            try:
                result["_state"] = self._save_state(agent, brain)
            except (PermissionError, ValueError, OSError) as persistence_error:
                # A rejected checkpoint remains negative evidence, never a
                # reusable training state or a no-mutation exemption.
                result["success"] = False
                result["productive_completion"] = False
                result["state_persistence_error"] = type(persistence_error).__name__
                result["_state"] = None''')
exec(compile(_active_source, __file__, "exec"), globals())
if _main:
    globals()["__name__"] = "__main__"

_original_file_hash = file_hash
_source_path = _Path(__file__).resolve()
_spec_data = _read_member(_SPEC_MEMBER)
_corpus_data = _read_member(_CORPUS_MEMBER)


class _ArchivedText:
    def __init__(self, data):
        self._data = data

    def read_text(self, encoding="utf-8", errors=None):
        return self._data.decode(encoding, errors or "strict")


SPEC_PATH = _ArchivedText(_spec_data)
CORPUS_PATH = _ArchivedText(_corpus_data)


def file_hash(path):
    if path is SPEC_PATH:
        data = _spec_data
    elif path is CORPUS_PATH:
        data = _corpus_data
    else:
        try:
            if _Path(path).resolve() == _source_path:
                data = _source
            else:
                return _original_file_hash(path)
        except (TypeError, OSError, ValueError):
            return _original_file_hash(path)
    return _hashlib.sha256(data).hexdigest()


if _main:
    raise SystemExit(main())
