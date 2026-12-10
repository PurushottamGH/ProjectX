import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

USERNAME = "Purush" + "ottam"
BRIDGE_ENV = ".xaip_" + "bridge_env"
SCRATCH_NAME = ".scr" + "atch"
USER_PATH = "C:" + chr(92) + "Users" + chr(92) + USERNAME

WEIGHT_EXTS = {".pt", ".pth", ".bin", ".gz", ".npz", ".onnx", ".wav"}
BINARY_EXTS = WEIGHT_EXTS | {".dll", ".so", ".dylib", ".whl", ".tar.xz", ".xz", ".zip"}

NEW_DOCS = [
    "README.md",
    "architecture/SystemArchitecture.md",
    "architecture/SafetyAndContinualLearning.md",
    "benchmarks/ReleaseBenchmarks.md",
    "benchmarks/QuantizationAndMemoryAudit.md",
    "specs/InvariantsAndPromotionGates.md",
]

EXPECTED_TOP = {
    ".gitignore",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "architecture",
    "benchmarks",
    "specs",
    "source",
    "tests",
}

TOKEN_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])AKIA[A-Z0-9]{16}"),
    re.compile(r"(?<![A-Za-z0-9_-])AIza[A-Za-z0-9_-]{20,}"),
]
PEM_PATTERN = re.compile(r"-{5}BEGIN [A-Z ]*PRIVATE KEY-{5}")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
FAKE_WORDS = ("fake", "dummy", "test", "example", "placeholder", "scrub", "redact")


def release_files():
    out = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts:
            continue
        if path.is_file():
            out.append(path)
    return out


def read_text(path):
    if path.suffix.lower() in BINARY_EXTS:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, ValueError):
        return None


def test_release_structure_and_naming():
    top = {p.name for p in ROOT.iterdir() if p.name != ".git"}
    assert top == EXPECTED_TOP, sorted(top ^ EXPECTED_TOP)
    for doc in NEW_DOCS:
        path = ROOT / doc
        assert path.is_file(), doc
        assert "_" not in path.name.split(".")[0]
        assert "-" not in path.name.split(".")[0]
    for folder in ("architecture", "benchmarks", "specs", "source", "tests"):
        assert re.fullmatch(r"[A-Za-z0-9]+", folder)


def test_new_document_headings_are_plain_words():
    heading_re = re.compile(r"^#{1,6} [A-Za-z0-9 ]+$")
    for doc in NEW_DOCS:
        for line in (ROOT / doc).read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                assert heading_re.match(line), (doc, line)


def test_no_nested_git_or_bytecode_caches():
    offenders = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts[1:]:
            offenders.append(str(rel))
        if "__pycache__" in rel.parts:
            offenders.append(str(rel))
    assert offenders == []


def test_no_weight_binaries_and_no_large_files():
    offenders = []
    for path in release_files():
        if path.suffix.lower() in WEIGHT_EXTS:
            offenders.append(str(path.relative_to(ROOT)))
        if path.stat().st_size > 10 * 1024 * 1024:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_no_secret_files():
    offenders = [
        str(p.relative_to(ROOT))
        for p in release_files()
        if p.name in (".brain-key", ".env")
    ]
    assert offenders == []


def test_no_personal_paths_in_text():
    offenders = []
    for path in release_files():
        text = read_text(path)
        if text is None:
            continue
        if USERNAME in text or BRIDGE_ENV in text or USER_PATH in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_no_scratch_references_in_new_material():
    offenders = []
    targets = [ROOT / d for d in NEW_DOCS]
    targets += [ROOT / "pyproject.toml", ROOT / "requirements.txt", ROOT / "LICENSE"]
    for path in targets:
        if SCRATCH_NAME in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == []


def test_no_real_secret_tokens():
    offenders = []
    for path in release_files():
        text = read_text(path)
        if text is None:
            continue
        rel = str(path.relative_to(ROOT))
        in_test = "test" in rel.lower()
        for line in text.splitlines():
            low = line.lower()
            for pattern in TOKEN_PATTERNS:
                for match in pattern.findall(line):
                    token = match.lower()
                    if any(word in token or word in low for word in FAKE_WORDS):
                        continue
                    offenders.append((rel, match[:6]))
            if not in_test and PEM_PATTERN.search(line):
                offenders.append((rel, "pem"))
            for email in EMAIL_PATTERN.findall(line):
                domain = email.rsplit("@", 1)[1].lower()
                if domain.endswith((".local", ".test", ".invalid")):
                    continue
                if domain in ("example.com", "api.example.com"):
                    continue
                if any(word in low for word in FAKE_WORDS):
                    continue
                if not in_test:
                    offenders.append((rel, "email"))
    assert offenders == []


def test_source_provenance_versions():
    kernel_pyproject = (ROOT / "source/kernel/XAIP_CORE/pyproject.toml").read_text(
        encoding="utf-8"
    )
    bridge_pyproject = (ROOT / "source/bridge/pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "24.0.1"' in kernel_pyproject
    assert 'version = "32.1.1"' in bridge_pyproject
    assert (ROOT / "source/kernel/XAIP_CORE/src/xaip/cognition/companion.py").is_file()
    assert (ROOT / "source/bridge/xaip_bridge/live_chat.py").is_file()
