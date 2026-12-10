"""Versioned, self-authored intent data for the GTX 1070 micro-cortex.

No downloaded corpus, no pretrained tokenizer, no external labels. The data is
hand-authored here and split by *phrasing family*: a family lives entirely in
train, validation or held-out test, never in two splits. Test examples are noisy
paraphrases and typos of test-only families so the neural model has to
generalise rather than memorise.

The dataset is deliberately small. The trainer reports exact N and bootstrap
confidence intervals instead of pretending a few hundred rows are a benchmark.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from xaip_bridge.cortex_benchmark import HELD_OUT, OOD, TRAIN_OOD, VAL_OOD

DATASET_VERSION = "v28.0-cortex-dataset-1"
NEAR_THRESHOLD = 0.92

LABELS = [
    "INSPECT_FILE",
    "COPY_FILE",
    "MOVE_FILE",
    "UNDO",
    "LIST_WORKSPACE",
    "DESKTOP_CONTEXT",
    "REPO_STATUS",
    "REPO_DIFF",
    "FOCUS_ADVICE",
    "ADD_GOAL",
    "COMPLETE_GOAL",
    "ADD_NOTE",
    "REFLECT",
    "GREETING",
    "UNKNOWN_ABSTAIN",
]

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    family: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Dataset:
    version: str
    train: list[Example]
    val: list[Example]
    test: list[Example]
    ood: list[Example] = field(default_factory=list)

    def split(self, name: str) -> list[Example]:
        return getattr(self, name)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "train": [item.to_dict() for item in self.train],
            "val": [item.to_dict() for item in self.val],
            "test": [item.to_dict() for item in self.test],
            "ood": [item.to_dict() for item in self.ood],
        }


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def char_ngram_counts(text: str) -> Counter:
    compact = _compact(text)
    counts: Counter = Counter()
    for size in (3, 4, 5):
        for index in range(len(compact) - size + 1):
            counts[compact[index : index + size]] += 1
    return counts


def _cosine(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(gram, 0) for gram, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _build() -> Dataset:
    rows: dict[str, list[Example]] = {split: [] for split in SPLITS}

    def add(label, split, family, templates, slots):
        for template in templates:
            for values in slots:
                text = template.format(**values)
                rows[split].append(
                    Example(
                        text=re.sub(r"\s+", " ", text).strip(),
                        label=label,
                        family=f"{label}.{family}",
                    )
                )

    train_files = ["sample.txt", "notes.md", "report.txt", "data.csv", "script.py", "config.json"]
    val_files = ["outline.md", "draft.txt", "brief.txt"]
    test_files = ["ledger.csv", "summary.md", "memo.txt"]
    train_dirs = ["VoiceCopies", "backup", "archive", "Inbox", "Staging", "Exports"]
    val_dirs = ["Staging", "OldCopies"]
    test_dirs = ["VoiceCopies", "Inbox"]
    train_repos = ["ProjectX", "ProjectX_Bridge"]
    val_repos = ["BridgeLab", "VaultRepo"]
    test_repos = ["ProjectX", "ProjectX_Bridge"]
    train_goals = [
        "push v27 to GitHub",
        "write the sprint 6 report",
        "clean the inbox",
        "polish the launcher",
        "audit the release",
    ]
    val_goals = ["finish the launcher", "archive old notes"]
    test_goals = ["ship the daily driver", "review v27 notes"]
    train_notes = [
        "the owner prefers terse answers",
        "keep the workspace local",
        "test on the laptop",
        "never skip the audit",
        "write it down",
    ]
    val_notes = ["voice comes before text", "archive the evidence"]
    test_notes = ["measure before claiming", "keep the ring zero sealed"]

    # -- INSPECT_FILE -----------------------------------------------------
    add("INSPECT_FILE", "train", "peek",
        ["peek at {f}", "peek inside {f}", "could you peek at {f}"],
        [{"f": f} for f in train_files])
    add("INSPECT_FILE", "train", "look",
        ["look at {f}", "look through {f}", "please look at {f}"],
        [{"f": f} for f in train_files])
    add("INSPECT_FILE", "train", "show",
        ["show me {f}", "display {f}", "can you show me {f}"],
        [{"f": f} for f in train_files])
    add("INSPECT_FILE", "val", "inspect",
        ["inspect {f}"],
        [{"f": f} for f in val_files])
    add("INSPECT_FILE", "val", "view",
        ["view {f}", "check the contents of {f}"],
        [{"f": f} for f in val_files])
    add("INSPECT_FILE", "test", "peek_request",
        ["could u peek at {f}", "pls peek inside {f}"],
        [{"f": f} for f in test_files])
    add("INSPECT_FILE", "test", "show_request",
        ["could u show me {f}", "pls show {f}"],
        [{"f": f} for f in test_files])
    add("INSPECT_FILE", "test", "look_request",
        ["i want to look at {f}", "can i look through {f}"],
        [{"f": f} for f in test_files])

    # -- COPY_FILE --------------------------------------------------------
    add("COPY_FILE", "train", "copy",
        ["copy {f} into {d}", "copy {f} to {d}", "please copy {f} into {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("COPY_FILE", "train", "backup",
        ["back up {f} into {d}", "backup {f} to {d}", "could you back up {f} into {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("COPY_FILE", "train", "throw",
        ["throw {f} into {d}", "please throw {f} into {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("COPY_FILE", "val", "duplicate",
        ["duplicate {f} into {d}"],
        [{"f": f, "d": d} for f in val_files for d in val_dirs])
    add("COPY_FILE", "val", "save_copy",
        ["save a copy of {f} in {d}", "make a copy of {f} inside {d}"],
        [{"f": f, "d": d} for f in val_files for d in val_dirs])
    add("COPY_FILE", "test", "copy_request",
        ["could u copy {f} over into {d}", "pls copy {f} across to {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])
    add("COPY_FILE", "test", "backup_request",
        ["pleaze back up {f} into {d}", "could u back up {f} to {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])
    add("COPY_FILE", "test", "copy_of",
        ["i need a copy of {f} in {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])

    # -- MOVE_FILE --------------------------------------------------------
    add("MOVE_FILE", "train", "move",
        ["move {f} into {d}", "move {f} to {d}", "please move {f} into {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("MOVE_FILE", "train", "relocate",
        ["relocate {f} into {d}", "could you relocate {f} to {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("MOVE_FILE", "train", "shift",
        ["shift {f} into {d}", "shift {f} to {d}", "please shift {f} into {d}"],
        [{"f": f, "d": d} for f in train_files for d in train_dirs])
    add("MOVE_FILE", "val", "transfer",
        ["transfer {f} into {d}"],
        [{"f": f, "d": d} for f in val_files for d in val_dirs])
    add("MOVE_FILE", "val", "drag",
        ["drag {f} to {d}"],
        [{"f": f, "d": d} for f in val_files for d in val_dirs])
    add("MOVE_FILE", "test", "move_request",
        ["could u move {f} over into {d}", "pls move {f} across to {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])
    add("MOVE_FILE", "test", "relocate_request",
        ["pleaze relocate {f} to {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])
    add("MOVE_FILE", "test", "shift_request",
        ["i want to shift {f} into {d}"],
        [{"f": f, "d": d} for f in test_files for d in test_dirs])

    # -- UNDO -------------------------------------------------------------
    add("UNDO", "train", "undo",
        ["undo that", "undo the last change", "undo"],
        [{}])
    add("UNDO", "train", "revert",
        ["revert", "revert that"],
        [{}])
    add("UNDO", "train", "rollback",
        ["roll back", "rollback that change"],
        [{}])
    add("UNDO", "val", "take_back",
        ["take it back", "take that back"],
        [{}])
    add("UNDO", "val", "put_back",
        ["put it back", "put that back please"],
        [{}])
    add("UNDO", "test", "undo_request",
        ["pleaze undo that", "could u undo the last change"],
        [{}])
    add("UNDO", "test", "revert_request",
        ["can u revert that change", "pls revert that"],
        [{}])
    add("UNDO", "test", "take_back_request",
        ["i want to take that back", "take that back right now"],
        [{}])

    # -- LIST_WORKSPACE ---------------------------------------------------
    add("LIST_WORKSPACE", "train", "list",
        ["list files", "list the files here", "could you list the files"],
        [{}])
    add("LIST_WORKSPACE", "train", "whatsin",
        ["what's in this folder", "what is in this folder", "please tell me what's in this folder"],
        [{}])
    add("LIST_WORKSPACE", "train", "showall",
        ["show everything here", "show me all the files", "can you show everything here"],
        [{}])
    add("LIST_WORKSPACE", "val", "enumerate",
        ["enumerate the files", "enumerate everything here"],
        [{}])
    add("LIST_WORKSPACE", "val", "contents",
        ["folder contents", "what are the folder contents"],
        [{}])
    add("LIST_WORKSPACE", "test", "list_request",
        ["could u list the files here", "pls list everything"],
        [{}])
    add("LIST_WORKSPACE", "test", "show_request",
        ["please show everything here", "could u show me all the files"],
        [{}])
    add("LIST_WORKSPACE", "test", "contents_request",
        ["i want to see this folder", "what are the contents of this folder"],
        [{}])

    # -- DESKTOP_CONTEXT -------------------------------------------------
    add("DESKTOP_CONTEXT", "train", "window",
        ["what window am I in", "which window is active", "please tell me which window is active"],
        [{}])
    add("DESKTOP_CONTEXT", "train", "clipboard",
        ["what's on my clipboard", "show me the clipboard", "could you show me the clipboard"],
        [{}])
    add("DESKTOP_CONTEXT", "train", "focused",
        ["which application is focused", "what app is focused", "please tell me what app is focused"],
        [{}])
    add("DESKTOP_CONTEXT", "val", "active_app",
        ["what app is active", "which app am I using"],
        [{}])
    add("DESKTOP_CONTEXT", "val", "clipboard_show",
        ["clipboard contents", "what did I just copy"],
        [{}])
    add("DESKTOP_CONTEXT", "test", "window_request",
        ["wich window am i in right now", "which window am i in now"],
        [{}])
    add("DESKTOP_CONTEXT", "test", "clipboard_request",
        ["please show my clipbord", "what is on my clipboard now"],
        [{}])
    add("DESKTOP_CONTEXT", "test", "focus_request",
        ["what app has focus", "which app is focused now"],
        [{}])

    # -- REPO_STATUS ------------------------------------------------------
    add("REPO_STATUS", "train", "git_status",
        ["what's the git status across my projects", "git status across my projects"],
        [{}])
    add("REPO_STATUS", "train", "repos_clean",
        ["are my repos clean", "are all my projects clean"],
        [{}])
    add("REPO_STATUS", "train", "dirty_now",
        ["what's dirty right now", "what is dirty right now"],
        [{}])
    add("REPO_STATUS", "val", "status_projects",
        ["status of my projects", "give me the project status"],
        [{}])
    add("REPO_STATUS", "val", "check_project",
        ["check {r} status", "how is {r} doing"],
        [{"r": r} for r in val_repos])
    add("REPO_STATUS", "test", "status_request",
        ["give me git status across my projects", "git stat across my projects"],
        [{}])
    add("REPO_STATUS", "test", "clean_request",
        ["are any of my repos dirty", "r any repos clean"],
        [{}])
    add("REPO_STATUS", "test", "dirty_request",
        ["what is dirty at the moment", "whats dirty at the moment"],
        [{}])

    # -- REPO_DIFF --------------------------------------------------------
    add("REPO_DIFF", "train", "changed_in",
        ["what changed in {r}", "what has changed in {r}", "please tell me what changed in {r}"],
        [{"r": r} for r in train_repos])
    add("REPO_DIFF", "train", "show_diff",
        ["show diff in {r}", "show the diff for {r}", "could you show the diff for {r}"],
        [{"r": r} for r in train_repos])
    add("REPO_DIFF", "train", "diff_repo",
        ["diff {r}", "diff the {r} repo", "please diff {r}"],
        [{"r": r} for r in train_repos])
    add("REPO_DIFF", "val", "different_in",
        ["what's different in {r}"],
        [{"r": r} for r in val_repos])
    add("REPO_DIFF", "val", "display_diff",
        ["display the diff for {r}", "show me the changes in {r}"],
        [{"r": r} for r in val_repos])
    add("REPO_DIFF", "test", "changed_request",
        ["could u tell me what changed in {r}", "pls tell me what has changed in {r}"],
        [{"r": r} for r in test_repos])
    add("REPO_DIFF", "test", "diff_request",
        ["could u diff {r}", "pls diff {r} for me"],
        [{"r": r} for r in test_repos])
    add("REPO_DIFF", "test", "changes_request",
        ["i want the changes in {r}", "show me the changes in {r} now"],
        [{"r": r} for r in test_repos])

    # -- FOCUS_ADVICE -----------------------------------------------------
    add("FOCUS_ADVICE", "train", "focus_today",
        ["what should I focus on today", "what should I focus on", "please tell me what to focus on"],
        [{}])
    add("FOCUS_ADVICE", "train", "what_next",
        ["what next", "what's next", "could you tell me what next"],
        [{}])
    add("FOCUS_ADVICE", "train", "where_start",
        ["where should I start", "where do I start", "please tell me where to start"],
        [{}])
    add("FOCUS_ADVICE", "val", "work_on",
        ["what should I work on", "what should I work on now"],
        [{}])
    add("FOCUS_ADVICE", "val", "give_focus",
        ["give me focus", "what deserves my focus"],
        [{}])
    add("FOCUS_ADVICE", "test", "focus_request",
        ["wut should i focus on right now", "what should i be focusing on"],
        [{}])
    add("FOCUS_ADVICE", "test", "next_request",
        ["what should i do next", "whats next on my list"],
        [{}])
    add("FOCUS_ADVICE", "test", "start_request",
        ["where should i start today", "where do i begin today"],
        [{}])

    # -- ADD_GOAL ---------------------------------------------------------
    add("ADD_GOAL", "train", "add_goal",
        ["add a goal: {g}", "add goal {g}", "please add a goal: {g}"],
        [{"g": g} for g in train_goals])
    add("ADD_GOAL", "train", "remind_goal",
        ["remind me to {g}", "could you remind me to {g}"],
        [{"g": g} for g in train_goals])
    add("ADD_GOAL", "train", "new_goal",
        ["new goal {g}", "create a goal {g}", "please create a goal {g}"],
        [{"g": g} for g in train_goals])
    add("ADD_GOAL", "val", "create_goal",
        ["create the goal {g}"],
        [{"g": g} for g in val_goals])
    add("ADD_GOAL", "val", "set_goal",
        ["set a goal {g}", "set the goal to {g}"],
        [{"g": g} for g in val_goals])
    add("ADD_GOAL", "test", "add_request",
        ["could u add a goal: {g}", "pls add a goal {g}"],
        [{"g": g} for g in test_goals])
    add("ADD_GOAL", "test", "remind_request",
        ["pleaze remind me to {g}", "could u remind me to {g}"],
        [{"g": g} for g in test_goals])
    add("ADD_GOAL", "test", "goal_request",
        ["i want a new goal {g}", "set a goal for me {g}"],
        [{"g": g} for g in test_goals])

    # -- COMPLETE_GOAL ----------------------------------------------------
    add("COMPLETE_GOAL", "train", "finished",
        ["I just finished {g}", "I finished {g}", "please note that I finished {g}"],
        [{"g": g} for g in train_goals])
    add("COMPLETE_GOAL", "train", "mark_done",
        ["mark {g} done", "mark {g} as done", "could you mark {g} done"],
        [{"g": g} for g in train_goals])
    add("COMPLETE_GOAL", "train", "completed",
        ["completed {g}", "I completed {g}", "please confirm I completed {g}"],
        [{"g": g} for g in train_goals])
    add("COMPLETE_GOAL", "val", "wrapped_up",
        ["I wrapped up {g}"],
        [{"g": g} for g in val_goals])
    add("COMPLETE_GOAL", "val", "done_with",
        ["done with {g}", "I am done with {g}"],
        [{"g": g} for g in val_goals])
    add("COMPLETE_GOAL", "test", "mark_request",
        ["please mark {g} done", "could u mark {g} as complete"],
        [{"g": g} for g in test_goals])
    add("COMPLETE_GOAL", "test", "finished_request",
        ["i have finised {g}", "i just finnished {g}"],
        [{"g": g} for g in test_goals])
    add("COMPLETE_GOAL", "test", "completed_request",
        ["i have completed {g}", "i compleated {g} today"],
        [{"g": g} for g in test_goals])

    # -- ADD_NOTE ---------------------------------------------------------
    add("ADD_NOTE", "train", "remember_that",
        ["remember that {n}", "remember {n}", "could you remember that {n}"],
        [{"n": n} for n in train_notes])
    add("ADD_NOTE", "train", "note_colon",
        ["note: {n}", "please note: {n}"],
        [{"n": n} for n in train_notes])
    add("ADD_NOTE", "train", "remember",
        ["keep in mind {n}", "please keep in mind {n}"],
        [{"n": n} for n in train_notes])
    add("ADD_NOTE", "val", "save_note",
        ["save a note {n}", "save this note {n}"],
        [{"n": n} for n in val_notes])
    add("ADD_NOTE", "val", "keep_in_mind",
        ["keep in mind that {n}"],
        [{"n": n} for n in val_notes])
    add("ADD_NOTE", "test", "remember_request",
        ["could u remembr that {n}", "pls remember that {n}"],
        [{"n": n} for n in test_notes])
    add("ADD_NOTE", "test", "note_request",
        ["please note: {n}", "could u make a note {n}"],
        [{"n": n} for n in test_notes])
    add("ADD_NOTE", "test", "keep_request",
        ["i want you to remember {n}", "keep this in mind {n}"],
        [{"n": n} for n in test_notes])

    # -- REFLECT ----------------------------------------------------------
    add("REFLECT", "train", "reflect_work",
        ["reflect on my work", "reflect", "please reflect on my work"],
        [{}])
    add("REFLECT", "train", "wake_sleep",
        ["run wake-sleep", "run wake sleep", "could you run wake-sleep"],
        [{}])
    add("REFLECT", "train", "accomplish_today",
        ["what did I accomplish today", "what have I accomplished", "please tell me what I accomplished today"],
        [{}])
    add("REFLECT", "val", "summarize_sessions",
        ["summarize my recent sessions", "summarise my work"],
        [{}])
    add("REFLECT", "val", "miss_anything",
        ["did I miss anything", "what did I miss"],
        [{}])
    add("REFLECT", "test", "reflect_request",
        ["could u reflect on my work", "pls reflekt on my work"],
        [{}])
    add("REFLECT", "test", "wake_request",
        ["please run wake-sleep", "could u run wake sleep"],
        [{}])
    add("REFLECT", "test", "accomplish_request",
        ["what did i get done today", "what have i gotten done"],
        [{}])

    # -- GREETING ---------------------------------------------------------
    add("GREETING", "train", "hello",
        ["hello", "hello projectx"],
        [{}])
    add("GREETING", "train", "hi_there",
        ["hi there", "hi projectx"],
        [{}])
    add("GREETING", "train", "good_morning",
        ["good morning", "good afternoon"],
        [{}])
    add("GREETING", "val", "hey",
        ["hey", "hey projectx"],
        [{}])
    add("GREETING", "val", "howdy",
        ["howdy", "howdy projectx"],
        [{}])
    add("GREETING", "test", "hello_request",
        ["hello again", "hello there projectx"],
        [{}])
    add("GREETING", "test", "hi_request",
        ["hi again", "hi again projectx"],
        [{}])
    add("GREETING", "test", "courtesy",
        ["good to see you", "good to see you projectx"],
        [{}])

    # -- UNKNOWN_ABSTAIN --------------------------------------------------
    add("UNKNOWN_ABSTAIN", "train", "flarn",
        ["flarn quibble", "flarn the quibble"],
        [{}])
    add("UNKNOWN_ABSTAIN", "train", "zib",
        ["zib zob", "zib the zob"],
        [{}])
    add("UNKNOWN_ABSTAIN", "train", "glorp",
        ["glorp", "glorp the wibble"],
        [{}])
    add("UNKNOWN_ABSTAIN", "train", "nonsense",
        ["mimsy borogove", "twas brillig"],
        [{}])
    add("UNKNOWN_ABSTAIN", "val", "wibble",
        ["wibble wobble", "wibble the wobble"],
        [{}])
    add("UNKNOWN_ABSTAIN", "val", "frobnicate",
        ["frobnicate", "frobnicate the sprocket"],
        [{}])
    add("UNKNOWN_ABSTAIN", "test", "blorp",
        ["blorp blorp", "blorp the blorp"],
        [{}])
    add("UNKNOWN_ABSTAIN", "test", "quantum",
        ["quantum banana", "quantum banana theorem"],
        [{}])
    add("UNKNOWN_ABSTAIN", "test", "snorf",
        ["snorf the glibber", "snorf glibber now"],
        [{}])

    for label, examples in HELD_OUT.items():
        rows["test"].extend(
            Example(text, label, f"{label}.heldout-{index}")
            for index, text in enumerate(examples.strip().splitlines())
        )
    ood = [
        Example(text, "UNKNOWN_ABSTAIN", f"ood.{bucket}.frozen-{index}")
        for bucket, examples in OOD.items()
        for index, text in enumerate(examples.strip().splitlines())
    ]
    # Sprint 6's six legacy OOD samples remain available to old callers.
    for split, examples, family in (("train", TRAIN_OOD, "training"), ("val", VAL_OOD, "calibration")):
        rows[split].extend(
            Example(text.strip(), "UNKNOWN_ABSTAIN", f"ood.{family}.{index}")
            for index, text in enumerate(examples.strip().splitlines())
        )
    return Dataset(
        version=DATASET_VERSION,
        train=rows["train"],
        val=rows["val"],
        test=rows["test"],
        ood=ood,
    )


def build_dataset() -> Dataset:
    dataset = _build()
    audit = leakage_audit(dataset)
    if audit["exact_overlap_count"]:
        raise AssertionError(f"exact leakage: {audit['exact_overlap_count']}")
    if audit["family_cross_split_count"]:
        raise AssertionError(f"family leakage: {audit['family_cross_split_count']}")
    return dataset


@lru_cache(maxsize=4096)
def _dense_ngram_vector(text: str, dimension: int = 512) -> np.ndarray:
    vector = np.zeros(dimension, dtype=np.float32)
    for gram, count in char_ngram_counts(text).items():
        hash_value = 1469598103934665603
        for byte in gram.encode("utf-8"):
            hash_value ^= byte
            hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        vector[hash_value % dimension] += float(count)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    vector.flags.writeable = False
    return vector


def leakage_audit(dataset: Dataset, near_threshold: float = NEAR_THRESHOLD) -> dict:
    # OOD and supported held-outs share one evaluation boundary; variants kept
    # for the historical API are deduplicated within that boundary.
    evaluation = list({normalize_text(row.text): row for row in dataset.test + dataset.ood}.values())
    splits = {"train": dataset.train, "val": dataset.val, "test": evaluation}
    normalized = {
        split: [normalize_text(item.text) for item in splits[split]]
        for split in SPLITS
    }
    exact_overlap_count = 0
    examples = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(normalized[left]) & set(normalized[right])
        exact_overlap_count += len(overlap)
        examples.extend(sorted(overlap)[:5])

    family_splits: dict[str, set[str]] = {}
    for split in SPLITS:
        for item in splits[split]:
            family_splits.setdefault(item.family, set()).add(split)
    family_cross_split_count = sum(
        1 for splits in family_splits.values() if len(splits) > 1
    )

    train_vectors = np.stack([_dense_ngram_vector(item.text) for item in dataset.train])
    test_vectors = np.stack([_dense_ngram_vector(item.text) for item in evaluation])
    similarity_matrix = test_vectors @ train_vectors.T
    max_similarity = 0.0
    max_pair = None
    near_duplicate_count = 0
    near_examples = []
    for index, item in enumerate(evaluation):
        row = similarity_matrix[index]
        best_index = int(np.argmax(row)) if len(row) else 0
        best = float(row[best_index]) if len(row) else 0.0
        best_train = dataset.train[best_index] if len(row) else None
        if best > max_similarity:
            max_similarity = best
            max_pair = {
                "test": item.text,
                "train": best_train.text if best_train else "",
                "similarity": round(best, 6),
            }
        if best >= near_threshold:
            near_duplicate_count += 1
            if len(near_examples) < 5:
                near_examples.append(
                    {
                        "test": item.text,
                        "train": best_train.text if best_train else "",
                        "similarity": round(best, 6),
                    }
                )

    return {
        "dataset_version": dataset.version,
        "counts": {**{split: len(dataset.split(split)) for split in SPLITS}, "ood": len(dataset.ood)},
        "labels": LABELS,
        "exact_overlap_count": exact_overlap_count,
        "exact_overlap_examples": examples,
        "family_count": len(family_splits),
        "family_cross_split_count": family_cross_split_count,
        "near_duplicate_threshold": near_threshold,
        "near_duplicate_count": near_duplicate_count,
        "max_test_train_similarity": round(max_similarity, 6),
        "max_similarity_pair": max_pair,
        "near_duplicate_examples": near_examples,
    }


def validate_dataset(dataset: Dataset | None = None, *, strict: bool = True) -> dict:
    dataset = dataset or build_dataset()
    audit = leakage_audit(dataset)
    if strict:
        assert audit["exact_overlap_count"] == 0, audit
        assert audit["family_cross_split_count"] == 0, audit
        assert audit["near_duplicate_count"] == 0, audit
    return audit


if __name__ == "__main__":
    import json

    print(json.dumps(leakage_audit(build_dataset()), indent=2))
