"""Two-channel realization with a fact-to-slot bijection check."""
from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass

from xaip_bridge.discourse_planner import Channel, Relation, ResponsePlan, plan_response

FRAMES = {
    "repo_clean": "{} is clean",
    "repo_changed": "{} has changes",
    "branch": "Branch {}",
    "changed_file": "Changed file {}",
    "tests_passed": "all {} core tests passed",
    "tests_passed_timed": "all {} core tests passed in {} seconds",
    "tests_passed_some": "{} core tests passed",
    "tests_passed_some_timed": "{} core tests passed in {} seconds",
    "tests_failed": "{} core tests failed",
    "tests_failed_timed": "{} core tests failed in {} seconds",
    "diagnosis_ready": "the test diagnosis is ready",
    "diagnosis_clean": "Diagnostics confirmed nothing broke",
    "diagnosis_failures": "Diagnostics detected test failures",
    "commit_staged": "the commit message is staged",
    "commit_skipped_clean": "no commit message was drafted because there are no changed files",
    "note_staged": "the note is staged",
    "draft_file": "Draft {}",
    "blocked_reason": "Blocked. {}",
    "blocked": "Blocked. Workspace policy forbids that step",
    "confirm_delete": "I need confirmation before deleting the file",
    "confirm": "I need confirmation for that step",
    "source_only": "the source made a claim that I have yet to verify",
    "contested": "the evidence for that step is disputed",
    "pushback_soft": "Just to clarify, {}",
    "pushback_pause": "Hold on — {}",
    "pushback_pause_action": "Hold on — {}, so I paused {}",
    "memory_recall": "From verified memory, {}",
    "memory_recall_topic": "On {}, verified memory shows {}",
    "memory_recall_empty": "I have no verified memory on record for {}",
    "memory_provenance": "Verified provenance {}",
    "thread_continuity": "You left {} at {}, last seen {}",
    "thread_blocker": "Open blocker {}",
    "thread_empty": "There is no active work thread on record yet",
    "skill_compiled": "I compiled the skill {}",
    "skill_compiled_ring": "I compiled the skill {} with an {} safety ceiling",
    "skill_executed": "ran the skill {}",
    "skill_executed_steps": "ran the skill {} in {}",
    "heartbeat_nudge": "{}",
    "heartbeat_evidence": "Evidence {}",
    "sleep_report": "Sleep consolidation finished - {}",
    "sleep_report_detail": "{}",
    "sleep_report_provenance": "Weights {}",
    "sleep_report_empty": "there is no sleep report on record yet",
    "step_failed_because": "{} failed because {}",
    "step_needs_clarity": "{} needs clearer details",
    "step_unidentified": "I could not identify one requested step",
    "step_returned": "the requested inspection returned",
    "file_read": "I inspected {}",
    "copy_ready": "the copy is complete",
    "move_ready": "the move is complete",
    "search_ready": "I found matching symbols",
    "search_empty": "the search returned no matching symbols",
    "undo_ready": "the last change is undone",
    "undo_empty": "there is nothing to undo yet",
    "goal_added": "I added the goal {}",
    "goal_completed": "I marked the goal {} complete",
    "note_added": "I saved the note {}",
    "focus_ready": "focus next on {}",
    "desktop_window": "you are in {} ({})",
    "desktop_unavailable": "the active desktop window is unavailable",
    "workspace_listed": "there are {} items in the workspace",
    "workspace_empty": "the workspace is empty",
    "commits_listed": "{} has {} recent commits",
    "commits_empty": "{} has no recent commits",
    "stage_listed": "there are {} staged drafts",
    "stage_empty": "there are no staged drafts",
    "reflection_ready": "the reflection summary is ready",
    "greeting": "I am here and ready to help",
}
# One-item counts need singular agreement ("1 core test failed", never
# "1 core tests failed").  The literal "1" keeps numeric-slot verification.
SINGULAR_FRAMES = {
    "tests_passed": "1 core test passed",
    "tests_passed_timed": "1 core test passed in {} seconds",
    "tests_passed_some": "1 core test passed",
    "tests_passed_some_timed": "1 core test passed in {} seconds",
    "tests_failed": "1 core test failed",
    "tests_failed_timed": "1 core test failed in {} seconds",
}
OPENERS = ("", "Right now, ", "In short, ", "After checking, ")
PLACEHOLDER_RE = re.compile(r"<[A-Z]+_\d+>")
_RAW_REF_RE = re.compile(r"\$\d+")
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_NUMERIC_KINDS = frozenset({"passed", "failed", "skipped", "count", "duration_s"})
_FREE_CONTEXT_KEYS = frozenset({"evidence", "memory", "topic", "state", "age", "blocker", "provenance"})
COLON_LABEL_PREFIX_RE = re.compile(
    r"(?:^|[.!?]\s+)[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,3}:\s"
)


def has_colon_label_prefix(text: str) -> bool:
    return bool(COLON_LABEL_PREFIX_RE.search(str(text or "").strip()))


def has_double_period(text: str) -> bool:
    return ".." in str(text or "")


_SINGULAR_NOUNS = {
    "tests": "test",
    "checks": "check",
    "failures": "failure",
    "files": "file",
    "items": "item",
    "entries": "entry",
    "commits": "commit",
    "notes": "note",
    "goals": "goal",
    "drafts": "draft",
    "threads": "thread",
    "blockers": "blocker",
    "windows": "window",
    "edits": "edit",
    "changes": "change",
    "seconds": "second",
    "minutes": "minute",
    "records": "record",
    "decisions": "decision",
    "proposals": "proposal",
}
_COUNT_ADJECTIVES = (
    "core|recent|active|executed|uncommitted|workspace|verified|staged"
)


def agree_singular_counts(delex_text: str, plan: ResponsePlan) -> str:
    """Agree authored count templates with a slot value of exactly one.

    The delexicalized templates pluralize for every count because they cannot see
    slot values.  Fix agreement on the template (before substitution) so a real
    slot value is never rewritten.  This is a runtime presentation fix; the frozen
    authored dataset and benchmark hash are unchanged.
    """
    for slot in plan.slots:
        if str(slot.value).strip() != "1":
            continue
        key = re.escape(slot.name)
        delex_text = re.sub(
            rf"\ball {key} (core )?tests\b",
            rf"the {slot.name} \1test",
            delex_text,
        )
        delex_text = re.sub(
            rf"\bevery one of {key} (core )?tests\b",
            rf"the {slot.name} \1test",
            delex_text,
        )
        delex_text = re.sub(
            rf"(?<!\S){key} ((?:(?:{_COUNT_ADJECTIVES}) ){{0,2}})"
            rf"(tests|checks|failures|files|items|entries|commits|notes|goals|"
            rf"drafts|threads|blockers|windows|edits|changes|seconds|minutes|"
            rf"records|decisions|proposals)\b",
            lambda match: f"{slot.name} {match.group(1)}{_SINGULAR_NOUNS[match.group(2)]}",
            delex_text,
        )
        delex_text = re.sub(
            rf"(?<!\S)({key} (?:core )?test) are\b", r"\1 is", delex_text
        )
        delex_text = re.sub(
            rf"(?<!\S)({key} (?:core )?test) were\b", r"\1 was", delex_text
        )
        delex_text = re.sub(
            rf"(?<!\S)there are {key}(?=\s|[,.;]|$)", f"there is {slot.name}", delex_text
        )
        delex_text = re.sub(
            rf"(?<!\S)there were {key}(?=\s|[,.;]|$)", f"there was {slot.name}", delex_text
        )
    return delex_text


def relexicalize_text(delex_text: str, plan: ResponsePlan) -> str:
    mapping = {slot.name: slot.value for slot in plan.slots}
    rendered = PLACEHOLDER_RE.sub(lambda match: mapping.get(match.group(0), match.group(0)), delex_text)
    if ".." in rendered and not any(".." in slot.value for slot in plan.slots):
        rendered = re.sub(r"\.\.+", ".", rendered)
    if not any(slot.value.endswith(("!", "?")) for slot in plan.slots):
        rendered = re.sub(r"([!?])\.", r"\1", rendered)
    return rendered


@dataclass(frozen=True)
class Realized:
    display_text: str
    voice_text: str
    opener: str = ""
    source: str = "sfg"
    delex_display: str = ""
    delex_voice: str = ""


def _line(clause, slots):
    if clause.frame == "focus_ready" and not clause.slots:
        return "the focus recommendation is ready"
    if clause.frame == "desktop_window" and len(clause.slots) == 1:
        return "you are in {}".format(slots[clause.slots[0]])
    if clause.frame == "memory_recall_empty" and not clause.slots:
        return "I have no verified memory on record for that"
    values = [slots[key] for key in clause.slots]
    frame = FRAMES[clause.frame]
    if (
        clause.frame in SINGULAR_FRAMES
        and values
        and str(values[0]).strip() == "1"
    ):
        frame = SINGULAR_FRAMES[clause.frame]
        values = values[1:]
    return frame.format(*values)


def _sentence(lines):
    if not lines:
        return "No verified results."
    groups = []
    prev_relation = None
    for text, relation in lines:
        if (
            not groups
            or relation in {Relation.BLOCKED, Relation.CONTRAST}
            or prev_relation == Relation.BLOCKED
        ):
            groups.append([text.rstrip(".")])
        else:
            groups[-1].append(text.rstrip("."))
        prev_relation = relation
    sentences = []
    for clauses in groups:
        lead = clauses[0][0].upper() + clauses[0][1:]
        if len(clauses) > 1:
            lead += "".join(", " + part for part in clauses[1:-1]) + ", and " + clauses[-1]
        sentences.append(lead.rstrip(".") + ".")
    return " ".join(sentences)


def _apply_opener(opener: str, sentence: str, slots: tuple) -> str:
    if not opener or not sentence:
        return opener + sentence
    if opener.endswith((", ", "— ")) and not (
        sentence.startswith(("I ", "I'", "ProjectX", "Ring ", "Blocked"))
        or any(sentence.startswith(slot.value) for slot in slots if slot.value)
    ):
        sentence = sentence[0].lower() + sentence[1:]
    return opener + sentence


def render(plan, channel, opener=""):
    slots = {slot.name: slot.value for slot in plan.slots}
    clauses = [(_line(clause, slots), clause.relation) for clause in plan.clauses]
    if channel == Channel.VOICE:
        chosen = []
        # Reserve space for any refusal before accepting incidental details.
        for pair in clauses:
            if pair[1] == Relation.BLOCKED and pair[0] not in [x[0] for x in chosen]:
                chosen.append(pair)
        for pair in clauses:
            if pair in chosen:
                continue
            trial = [item for item in clauses if item in chosen or item == pair]
            if len(_apply_opener(opener, _sentence(trial), plan.slots).split()) <= 30:
                chosen = trial
        chosen = [item for item in clauses if item in chosen]
        while chosen and len(_apply_opener(opener, _sentence(chosen), plan.slots).split()) > 30:
            chosen.pop(0)
        return _apply_opener(opener, _sentence(chosen), plan.slots)
    lead = _apply_opener(opener, _sentence(clauses), plan.slots)
    details = [_line(clause, slots) for clause in plan.details]
    return lead + ("\n" + "\n".join(f"• {line}" for line in details) if details else "")


def _relexicalize_delex(delex_text: str, plan: ResponsePlan) -> str:
    return relexicalize_text(delex_text, plan)


def _slot_pattern(slot) -> re.Pattern[str]:
    if slot.key in _NUMERIC_KINDS:
        return re.compile(r"(?<![A-Za-z0-9_])(?<!\d\.)" + re.escape(slot.value) + r"(?![A-Za-z0-9_])(?!\.\d)")
    return re.compile(re.escape(slot.value))


def _verify_surface_entities(text: str, required_slots, optional_slots, *, has_timeout_cause: bool) -> bool:
    residual = text
    required_keys = {slot.name for slot in required_slots}
    candidates = sorted((*required_slots, *optional_slots), key=lambda item: (-len(item.value), item.name))
    for slot in candidates:
        pattern = _slot_pattern(slot)
        match = pattern.search(residual)
        if match:
            residual = residual[:match.start()] + " __SLOT__ " + residual[match.end():]
        elif slot.name in required_keys:
            return False
    extra_nums = _NUMERIC_TOKEN_RE.findall(residual)
    for num in extra_nums:
        if num == "30" and has_timeout_cause:
            continue
        return False
    return True


def _mask_free_context_slots(plan: ResponsePlan, text: str) -> str:
    masked = text
    candidates = sorted(
        (slot for slot in plan.slots if slot.key in _FREE_CONTEXT_KEYS),
        key=lambda item: (-len(item.value), item.name),
    )
    for slot in candidates:
        pattern = _slot_pattern(slot)
        masked = pattern.sub(" __CONTEXT__ ", masked, count=1)
    return masked


def check_channel_polarity(plan: ResponsePlan, channel: Channel, text: str) -> bool:
    masked_text = _mask_free_context_slots(plan, text)
    low = " " + re.sub(r"\s+", " ", masked_text.casefold()).strip() + " "
    all_frames = {clause.frame for clause in (*plan.clauses, *plan.details)}
    core_frames = {clause.frame for clause in plan.clauses}
    action_values = " ".join(slot.value.casefold() for slot in plan.slots if slot.key == "action")

    has_pass = any(frame.startswith("tests_passed") for frame in core_frames)
    has_fail = any(frame.startswith("tests_failed") for frame in core_frames)
    if has_pass and not has_fail:
        if not re.search(r"\bpass(?:ed|ing)?\b", low):
            return False
        if re.search(r"(?<!\bno )(?<!\bzero )\b(?:core\s+)?tests?\s+failed\b|\bfailing\s+tests?\b", low):
            return False
    if has_fail and not has_pass:
        if not re.search(r"\bfail(?:ed|ing|ure|ures)?\b", low):
            return False
        if re.search(r"\b(?:core\s+)?tests?\s+passed\b|\ball\s+\d+\s+(?:core\s+)?tests?\s+passed\b", low):
            return False

    if "diagnosis_clean" in all_frames and "diagnosis_failures" not in all_frames:
        if channel == Channel.TEXT and not re.search(
            r"\bnothing broke\b|\bno (?:test )?failures\b|\bzero failures\b|\ball clear\b|\bpassed cleanly\b",
            low,
        ):
            return False
        if re.search(r"\bfailures detected\b|\btest failures detected\b|(?<!nothing )(?<!none )(?<!never )\bbroke\b", low):
            return False
    if "diagnosis_failures" in all_frames and "diagnosis_clean" not in all_frames:
        if channel == Channel.TEXT and not re.search(r"\bfail(?:ure|ures|ed|ing)\b|\bbroke\b", low):
            return False
        if re.search(r"\bnothing broke\b|\bno (?:test )?failures\b|\bzero failures\b|\ball checks clear\b", low):
            return False

    # v31 surfaces: a compiled skill, an executed skill and a finished sleep
    # pass all carry a success polarity that a realization may never flip.
    if {"skill_compiled", "skill_compiled_ring"} & core_frames:
        if re.search(r"\b(?:failed to compile|could not compile|couldn't compile|did not compile|not compiled)\b", low):
            return False
    if {"skill_executed", "skill_executed_steps"} & core_frames:
        if re.search(r"\b(?:never ran|did not run|didn't run|failed to run|not executed)\b", low):
            return False
    if "sleep_report" in core_frames:
        if re.search(r"\b(?:sleep pass failed|consolidation failed|failed before training|no sleep report|not run a sleep consolidation)\b", low):
            return False
    if "sleep_report_empty" in core_frames:
        if re.search(r"\bsleep consolidation finished\b|\bthe sleep pass (?:finished|completed)\b|\bconsolidation completed\b", low):
            return False

    if "repo_clean" in core_frames and "repo_changed" not in core_frames:
        if not re.search(r"\bclean\b|\bno (?:uncommitted )?(?:changes|edits)\b|\bunmodified\b|\bup to date\b", low):
            return False
        if re.search(r"\bhas changes\b|\bhas uncommitted\b|\bis dirty\b|\bmodified files\b|\bworking tree has edits\b", low):
            return False
    if "repo_changed" in core_frames and "repo_clean" not in core_frames:
        if not re.search(r"\bchanges?\b|\bedits?\b|\bdirty\b|\bmodifi(?:ed|cations?)\b|\buncommitted\b", low):
            return False
        if re.search(
            r"\bis clean\b|\btree is clean\b|\blooks clean\b|\bstays clean\b|\bno (?:uncommitted )?changes\b|\bclean working tree\b",
            low,
        ):
            return False

    if "commit_staged" in core_frames and "commit_skipped_clean" not in core_frames:
        if not re.search(r"\bcommit\b", low) or not re.search(
            r"\bstaged\b|\bdrafted\b|\bprepared\b|\bsaved\b|\bready\b", low
        ):
            return False
        if re.search(
            r"\bno commit\b|\bnot drafted\b|\bwasn't drafted\b|\bdidn't draft\b|\bskipped\b|\bnot staged\b|\bwasn't staged\b",
            low,
        ):
            return False
    if "commit_skipped_clean" in core_frames and "commit_staged" not in core_frames:
        if not re.search(r"\bcommit\b", low) or not re.search(
            r"\bno commit\b|\bnot drafted\b|\bwasn't drafted\b|\bdidn't draft\b|\bskipped\b|\bno changed\b|\bno changes\b|\bclean\b|\bnothing changed\b|\bno edits\b",
            low,
        ):
            return False
        if re.search(
            r"\bcommit message is staged\b|\bcommit is staged\b|\bstaged the commit\b|(?<!not )(?<!no )\bdrafted (?:a|the) commit\b|(?<!not )(?<!no )\bprepared (?:a|the) commit\b",
            low,
        ):
            return False

    if {"blocked", "blocked_reason"} & core_frames:
        if re.search(r"\bconfirm", low):
            return False
        if not re.search(
            r"\bblocked\b|\bforbid|\bcannot\b|\bcan't\b|\blocked\b|\boverrid|\bnot permitted\b|\brefus|\bpolicy\b|\bdisallow|\bdenied\b|\bread-only\b|\bactive writable\b",
            low,
        ):
            return False
    if {"confirm", "confirm_delete"} & core_frames:
        if not re.search(r"\bconfirm", low):
            return False
        if "confirm_delete" in core_frames and "confirm" not in core_frames and not re.search(r"\bdelet", low):
            return False

    if "step_failed_because" in core_frames:
        if not re.search(
            r"\bfail|\bcould not\b|\bcouldn't\b|\bunable\b|\berror\b|\bdid not\b|\bdidn't\b|\brejected\b|\btimed out\b|\bnot found\b|\balready exists\b|\bunavailable\b",
            low,
        ):
            return False
        if re.search(r"\bcompleted successfully\b|\bsucceeded\b", low):
            return False
    if "step_needs_clarity" in core_frames and not re.search(
        r"\bclear|\bclarif|\bdetail|\bambiguous\b|\bspecify\b|\bmore info\b", low
    ):
        return False
    if "step_unidentified" in core_frames and not re.search(
        r"\bidentify\b|\brecogni[zs]e\b|\bunrecogni[zs]ed\b|\bunderstand\b|\bunresolved\b|\bunknown\b|\bcould not match\b|\bcouldn't match\b|\bdidn't catch\b|\bunidentified\b",
        low,
    ):
        return False

    if "copy_ready" in core_frames and "move_ready" not in core_frames:
        if not re.search(r"\bcop(?:y|ied|ying)\b", low) or not re.search(
            r"\bcomplete(?:d)?\b|\bdone\b|\bfinished\b|\bcopied\b|\bready\b", low
        ):
            return False
        if "moving" not in action_values and re.search(r"\bmove is complete\b|\bmoved\b|\bcompleted the move\b", low):
            return False
    if "move_ready" in core_frames and "copy_ready" not in core_frames:
        if not re.search(r"\bmov(?:e|ed|ing)\b", low) or not re.search(
            r"\bcomplete(?:d)?\b|\bdone\b|\bfinished\b|\bmoved\b|\bready\b", low
        ):
            return False
        if "copying" not in action_values and re.search(r"\bcopy is complete\b|\bcopied\b|\bcompleted the copy\b", low):
            return False

    if "undo_ready" in core_frames and "undo_empty" not in core_frames:
        if not re.search(r"\bundone\b|\bundid\b|\bundo\b|\brevers|\brolled back\b|\breverted\b", low):
            return False
        if re.search(
            r"\bnothing to undo\b|\bno change(?:s)? to undo\b|\bcannot undo\b|\bcouldn't undo\b|\bno previous\b",
            low,
        ):
            return False
    if "undo_empty" in core_frames and "undo_ready" not in core_frames:
        if not re.search(
            r"\bnothing to undo\b|\bno change(?:s)? to undo\b|\bnothing (?:left )?to undo\b|\bno previous\b.*\bundo\b",
            low,
        ):
            return False
        if re.search(r"\bis undone\b|\bhas been undone\b|\bchange is reversed\b|\bundid\b|\breverted\b|\brolled back\b", low):
            return False

    if "desktop_window" in core_frames and "desktop_unavailable" not in core_frames:
        if re.search(r"\bunavailable\b|\bno active window\b|\bcouldn't read the (?:active|foreground) window\b", low):
            return False
    if "desktop_unavailable" in core_frames and "desktop_window" not in core_frames:
        if not re.search(r"\bunavailable\b|\bcould not read\b|\bcouldn't read\b|\bno active\b|\bnot available\b", low):
            return False
        if re.search(r"\byou are in\b|\bactive window is\b", low):
            return False

    if "workspace_listed" in core_frames and "workspace_empty" not in core_frames:
        if re.search(r"\bworkspace is empty\b|\bempty workspace\b|\bno workspace items\b", low):
            return False
    if "workspace_empty" in core_frames and "workspace_listed" not in core_frames:
        if not re.search(r"\bempty\b|\bno files\b|\bno items\b|\bnothing (?:is )?in the workspace\b", low):
            return False

    if "commits_listed" in core_frames and "commits_empty" not in core_frames:
        if re.search(r"\bno (?:recent )?commits\b|\bzero commits\b", low):
            return False
    if "commits_empty" in core_frames and "commits_listed" not in core_frames:
        if not re.search(r"\bno (?:recent )?commits\b|\bzero commits\b", low):
            return False

    if "stage_listed" in core_frames and "stage_empty" not in core_frames:
        if re.search(r"\bno staged drafts\b|\bno drafts staged\b|\bstage is empty\b", low):
            return False
    if "stage_empty" in core_frames and "stage_listed" not in core_frames:
        if not re.search(r"\bno (?:staged )?drafts\b|\bempty\b|\bnothing staged\b", low):
            return False

    if "search_ready" in core_frames and "search_empty" not in core_frames:
        if re.search(r"\bno matching\b|\bno matches\b|\bno symbols found\b", low):
            return False
    if "search_empty" in core_frames and "search_ready" not in core_frames:
        if not re.search(r"\bno matching\b|\bno matches\b|\bno symbols\b|\bzero match(?:es|ing)\b", low):
            return False

    if "source_only" in core_frames and not re.search(
        r"\bclaim\b|\bunverified\b|\byet to verify\b|\bnot verified\b|\bunchecked\b", low
    ):
        return False
    if "contested" in core_frames and not re.search(r"\bdisput|\bcontest|\bconflict", low):
        return False

    has_pushback_soft = "pushback_soft" in core_frames
    has_pushback_pause = bool({"pushback_pause", "pushback_pause_action"} & core_frames)
    if has_pushback_soft and not has_pushback_pause:
        if not re.search(
            r"\bclarif|\bactually\b|\bto be clear\b|\bcaveat\b|\bnote that\b|\bworth flagging\b|\bkeep in mind\b|\bdiscrepanc|\bmismatch|\bverified record\b",
            low,
        ):
            return False
        if re.search(
            r"\bhold on\b|\bwait a moment\b|\bpaus(?:e|ed|ing)\b|\bblocked\b|\baligned\b|\bpremise matches\b",
            low,
        ):
            return False
    if has_pushback_pause and not has_pushback_soft:
        if not re.search(r"\bhold on\b|\bwait a moment\b|\bpaus(?:e|ed|ing)\b|\bstop\b", low):
            return False
        if re.search(r"\bcompleted successfully\b|\bsucceeded\b|\baligned\b|\bpremise matches\b|\bconfirm", low):
            return False

    has_recall = bool({"memory_recall", "memory_recall_topic"} & core_frames)
    has_recall_empty = "memory_recall_empty" in core_frames
    if has_recall and not has_recall_empty:
        if not re.search(r"\bmemory\b|\brecord\b|\brecall|\bverified\b|\bfound\b|\blog\b", low):
            return False
        if re.search(
            r"\bno verified memory\b|\bnothing verified\b|\bno matching memory\b|\bnot on record\b|\bfound nothing\b",
            low,
        ):
            return False
    if has_recall_empty and not has_recall:
        if not re.search(
            r"\bno verified memory\b|\bno memory\b|\bnothing verified\b|\bnot on record\b|\bno matching\b|\bfound nothing\b",
            low,
        ):
            return False
        if re.search(
            r"\bverified memory shows\b|\bverified record notes\b|\bverified memory recalls\b|\bfrom verified memory\b|\bverified log recalls\b",
            low,
        ):
            return False

    has_thread = "thread_continuity" in core_frames
    has_thread_empty = "thread_empty" in core_frames
    if has_thread and not has_thread_empty:
        if not re.search(r"\bleft\b|\bthread\b|\bstate\b|\bseen\b|\brecently\b|\bas of\b", low):
            return False
        if re.search(
            r"\bno active work thread\b|\bno tracked work threads\b|\bno active continuity thread\b|\bnot see an active\b",
            low,
        ):
            return False
    if has_thread_empty and not has_thread:
        if not re.search(
            r"\bno active work thread\b|\bno tracked work threads\b|\bno active continuity thread\b|\bnot see an active\b|\bno active threads\b",
            low,
        ):
            return False
        if re.search(r"\byou left\b|\blast verified state\b|\bthread stands\b", low):
            return False

    if channel == Channel.TEXT:
        if "memory_provenance" in all_frames and re.search(r"\bunverified provenance\b|\bno provenance\b", low):
            return False
        if "thread_blocker" in all_frames and re.search(r"\bno blockers\b|\bzero blockers\b", low):
            return False
    return True


def verify_bijection(plan: ResponsePlan, output: Realized) -> bool:
    if not isinstance(plan, ResponsePlan) or not isinstance(output, Realized):
        return False
    if plan != plan_response(None, plan._steps):
        return False
    keys = [slot.name for slot in plan.slots]
    uses = [key for clause in (*plan.clauses, *plan.details) for key in clause.slots]
    if len(keys) != len(set(keys)) or sorted(keys) != sorted(uses):
        return False
    if output.source == "sfg":
        if output.opener not in OPENERS:
            return False
        try:
            expected_display = render(plan, Channel.TEXT, output.opener)
            expected_voice = render(plan, Channel.VOICE, output.opener)
            return (
                output.display_text == expected_display
                and output.voice_text == expected_voice
                and len(output.voice_text.split()) <= 30
                and not has_colon_label_prefix(output.voice_text)
                and not has_colon_label_prefix(output.display_text.split("\n", 1)[0])
                and not has_double_period(output.display_text)
                and not has_double_period(output.voice_text)
            )
        except (KeyError, ValueError, IndexError):
            return False

    display = output.display_text
    voice = output.voice_text
    if not isinstance(display, str) or not isinstance(voice, str):
        return False
    if not display.strip() or not voice.strip():
        return False
    voice_words = voice.split()
    if not (0 < len(voice_words) <= 30):
        return False
    if "•" in voice or "\n" in voice:
        return False
    if has_colon_label_prefix(voice) or has_colon_label_prefix(display.split("\n", 1)[0]):
        return False
    if has_double_period(display) or has_double_period(voice):
        return False
    for text in (display, voice):
        if "here is what happened" in text.casefold():
            return False
        if _RAW_REF_RE.search(text) or PLACEHOLDER_RE.search(text):
            return False

    slot_map = {slot.name: slot for slot in plan.slots}
    clause_keys = [key for clause in plan.clauses for key in clause.slots]
    detail_keys = [key for clause in plan.details for key in clause.slots]
    has_timeout_cause = any(
        slot.key == "cause" and "timed out after 30 seconds" in slot.value
        for slot in plan.slots
    )

    if output.delex_display:
        if has_double_period(output.delex_display) or has_colon_label_prefix(output.delex_display.split("\n", 1)[0]):
            return False
        stripped = PLACEHOLDER_RE.sub(" ", output.delex_display)
        if _NUMERIC_TOKEN_RE.search(stripped):
            return False
        disp_ph = PLACEHOLDER_RE.findall(output.delex_display)
        if sorted(disp_ph) != sorted(keys):
            return False
        if _relexicalize_delex(output.delex_display, plan) != display:
            return False

    if output.delex_voice:
        if "•" in output.delex_voice or "\n" in output.delex_voice:
            return False
        if has_double_period(output.delex_voice) or has_colon_label_prefix(output.delex_voice):
            return False
        voice_ph = PLACEHOLDER_RE.findall(output.delex_voice)
        if not (Counter(voice_ph) <= Counter(keys)) or not (Counter(clause_keys) <= Counter(voice_ph)):
            return False
        if _relexicalize_delex(output.delex_voice, plan) != voice:
            return False

    if not _verify_surface_entities(display, plan.slots, (), has_timeout_cause=has_timeout_cause):
        return False
    clause_slots = tuple(slot_map[key] for key in clause_keys)
    detail_slots = tuple(slot_map[key] for key in detail_keys)
    if not _verify_surface_entities(voice, clause_slots, detail_slots, has_timeout_cause=has_timeout_cause):
        return False

    return (
        check_channel_polarity(plan, Channel.TEXT, display)
        and check_channel_polarity(plan, Channel.VOICE, voice)
    )


class SFGRealizer:
    def __init__(self, neural_realizer=None):
        self.openers = deque(maxlen=2)
        self._last_base = None
        self.neural_realizer = neural_realizer
        self.neural_fallback_count = 0

    def realize(self, plan):
        fallback = Realized("The response failed verification.", "The response failed verification.")
        try:
            base_leading = tuple(render(plan, Channel.VOICE, "").casefold().split()[:3])
        except (KeyError, ValueError, IndexError):
            return fallback
        if base_leading != self._last_base:
            self.openers.clear()
            self._last_base = base_leading
        if self.neural_realizer is not None and getattr(self.neural_realizer, "active", False):
            try:
                candidate = self.neural_realizer.realize(plan, avoid_openers=tuple(self.openers))
            except Exception:
                candidate = None
            if isinstance(candidate, Realized) and verify_bijection(plan, candidate):
                self.openers.append(tuple(candidate.voice_text.casefold().split()[:3]))
                return candidate
            self.neural_fallback_count += 1
        for opener in OPENERS:
            try:
                display = render(plan, Channel.TEXT, opener)
                spoken = render(plan, Channel.VOICE, opener)
            except (KeyError, ValueError, IndexError):
                return fallback
            leading = tuple(spoken.casefold().split()[:3])
            if leading in self.openers:
                continue
            result = Realized(display, spoken, opener)
            if verify_bijection(plan, result):
                self.openers.append(leading)
                return result
        return fallback
