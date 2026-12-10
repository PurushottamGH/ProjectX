"""Load all byte-preserved permission/interface regressions from Phase 38 evidence."""
from hashlib import sha256 as _sha256
from pathlib import Path as _Path
import tarfile as _tarfile

_ARCHIVE = _Path(__file__).resolve().parents[2] / "releases" / "PHASE38_EVIDENCE.tar.xz"
_MEMBER = "XAIP_CORE/tests/test_v1800_permissions_and_interfaces.py"
with _tarfile.open(_ARCHIVE, "r:xz") as _archive:
    _source = _archive.extractfile(_MEMBER).read()
if len(_source) != 257110 or _sha256(_source).hexdigest() != "8e8de3bcf213c1dfca1d81d525f05e0befd20ce51354be48e5f73e366b0b1b5f":
    raise ImportError("archived retained regression module failed its byte-integrity check")
# Preserve the historical source bytes; adapt only the two obsolete harness
# expectations to the retained path-rebasing and explicit-exclusion contracts.
_effective_source = _source.decode("utf-8")
_obsolete_chain = 'Count root-level text files then collect those files into "One" then collect them into "Two".'
_stale_read = 'Count root-level text files then collect those files into "One" then read "First and if.txt".'
assert _effective_source.count(_obsolete_chain) == 1
_effective_source = _effective_source.replace(_obsolete_chain, _stale_read)
_privacy_start = _effective_source.index('def _p49_test_privacy_fix2_accepted_alias_destination_first_selection(')
_privacy_end = _effective_source.index('\ndef ', _privacy_start)
_privacy_source = _effective_source[_privacy_start:_privacy_end]
_old_projection = '    assert native["actions"][0]["moves"] == {"Parcel.txt": "Tray/Parcel.txt"}'
_new_projection = '''    action = native["actions"][0]
    assert action["moves"]["Parcel.txt"] == "Tray/Parcel.txt"
    assert set(action["moves"]) <= {"Parcel.txt", "private.txt"}
    assert "private.txt" in action["exclusions"] or "private.txt" not in action["moves"]
    assert "private.txt" in native["constraints"]["exclude"]'''
assert _privacy_source.count(_old_projection) == 1
_privacy_source = _privacy_source.replace(_old_projection, _new_projection)
_old_final = '    assert result["intent"]["actions"][0]["moves"] == {"Parcel.txt": "Tray/Parcel.txt"}'
_new_final = '''    moves = [action for action in result["plan"]["actions"] if action["kind"] == "move"]
    assert [(action["source"], action["destination"]) for action in moves] == [("Parcel.txt", "Tray/Parcel.txt")]
    assert all(action.get("source") != "private.txt" for action in result["plan"]["actions"])'''
assert _privacy_source.count(_old_final) == 1
_privacy_source = _privacy_source.replace(_old_final, _new_final)
_effective_source = _effective_source[:_privacy_start] + _privacy_source + _effective_source[_privacy_end:]
exec(compile(_effective_source, __file__, "exec"), globals())


def _current_chained_move_rebases_exact_sources(observed):
    _, state = observed
    intent = _p10_compile_task(_obsolete_chain, state)
    assert intent["clarification"] is None
    assert len(intent["actions"]) == 3
    count, first, second = intent["actions"]
    assert count["kind"] == "inspect" and first["kind"] == second["kind"] == "organize"
    assert set(first["moves"]) == set(count["paths"])
    assert first["moves"] == {path: "One/" + path for path in count["paths"]}
    assert second["moves"] == {"One/" + path: "Two/" + path for path in count["paths"]}
    assert set(second["paths"]) == set(first["moves"].values())
    assert second["depends_on"] == [first["id"]]


TestV1800GeneralContractLanguage.test_chained_move_rebases_exact_sources = staticmethod(_current_chained_move_rebases_exact_sources)
