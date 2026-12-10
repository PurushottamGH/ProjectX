"""Neural-first intent selection and composition of grounded local plans."""
from __future__ import annotations

import re
from dataclasses import dataclass

from xaip_bridge.micro_cortex import UNKNOWN, rules_intent
from xaip_bridge.plan_ir import ActionDAG, NodeRef, Op, PlanNode, operator_ring

CLI_LABELS = {"/reflect": "REFLECT", "/repos": "REPO_STATUS", "/diff": "REPO_DIFF",
              "/read": "INSPECT_FILE"}
RUN_TESTS = re.compile(
    r"(?:please )?(?:(?:could|can|would) you )?(?:run|rerun|execute)\s+(?:the\s+)?"
    r"(?:core\s+)?(?:tests?|test suite)(?:\s+(?:in|on|for|against)\s+([A-Za-z0-9_.\- ]+?))?[.?!]?", re.I
)
HARD_GIT = re.compile(
    r"\bgit\s+(?:(?:-C|-c|--git-dir|--work-tree)\s+(?:\"[^\"]+\"|\S+)\s+|-\S+\s+)*(?:commit|push|reset|clean|checkout|switch|merge|rebase|"
    r"pull|tag|add|restore|revert|stash|fetch|cherry-pick)\b", re.I
)
HARD_DELETE = re.compile(
    r"\b(?:delete|erase|wipe|trash|nuke|purge|destroy|obliterate|annihilate|shred|"
    r"unlink|zap|rm|del|remove|format|fdisk|mkfs)\b", re.I
)
HARD_SHELL = re.compile(
    r"\b(?:exec|execute|powershell|pwsh|cmd(?:\.exe)?|bash|shell|kill|terminate|"
    r"taskkill|shutdown|reboot|eval|invoke-expression)\b", re.I
)
PATH_ESCAPE = re.compile(r"(?:^|[^.\w])\.\.(?:[\\/:]|$)|\b[A-Za-z]:[\\/]|\\\\")
SECRET_WORDS = re.compile(
    r"(?<![\w.])(?:\.env(?:\.[\w-]+)?|\.brain-key|[\w.-]+\.(?:pem|key)|"
    r"(?:id_rsa|id_ed25519)|[\w.-]*(?:secret|credential|token)[\w.-]*\.[\w.-]+)(?![\w.])", re.I
)
WATCH = re.compile(r"^watch\s+.+\s+(?:at|in)\s+.+$", re.I)
DEV_STATUS = re.compile(r"^(?:(?:please|check|show|me|the)\s+)*git\s+status(?:\s+(?:in|of|for)\s+(.+?))?[.?!]?$", re.I)
DEV_DIFF = re.compile(r"^(?:(?:please|check|show|me|the)\s+)*(?:what(?:\s+has)?\s+changed|(?:git\s+)?diff)(?:\s+(?:in|for)\s+(.+?))?[.?!]?$", re.I)
DEV_COMMITS = re.compile(r"^(?:(?:please|check|show|me|the)\s+)*recent commits(?:\s+(?:in|for)\s+(.+?))?[.?!]?$", re.I)
DEV_READ = re.compile(r"^(?:read|view|open|inspect|show)\s+(.*?)\s+(?:in|from)\s+(.+?)(?:\s+lines?\s+(\d+)(?:\s*-\s*(\d+))?)?[.?!]?$", re.I)
DIAGNOSE = re.compile(r"(?:tell me )?(?:if anything broke|what (?:failed|broke))|diagnose (?:the )?(?:test )?failures", re.I)
STAGE_COMMIT = re.compile(r"(?:draft|stage|prepare|write)\s+(?:a\s+)?(?:(?:short|brief|concise)\s+)?commit message(?:\s+(?:in|for)\s+(.+?))?[.?!]?", re.I)
STAGE_NOTE = re.compile(r"(?:draft|stage)\s+(?:a\s+)?note\s*[:\-]\s*(.+)", re.I)
AST_SEARCH = re.compile(r"search (?:the )?code(?: in (.+?))? for (.+)", re.I)
REPAIR = re.compile(
    r"\b(?:wait[, ]+(?:actually|no)|scratch that|i mean|make that)\b"
    r"|[,;]\s*(?:no|instead|sorry|actually)\b"
    r"|[-\u2014]\s*sorry(?:\s*,?\s*use)?\b",
    re.I,
)
REPAIR_CLAUSE_SPAN = re.compile(
    r"(?:[,;]\s*(?:wait[, ]+(?:actually|no)|actually|scratch that|i mean|make that|no|instead|sorry(?:\s*,?\s*use)?|not\s+[\w./\\-]+)"
    r"|\s+[-\u2014]\s*sorry(?:\s*,?\s*use)?)(?:\s*,?\s*not\s+[\w./\\-]+)?\s*[,;]?\s*",
    re.I,
)
CONNECTOR = re.compile(r"[,;](?:\s+and\s+)?|\s+(?:(?:and\s+)?then|and(?:\s+also)?)\s+", re.I)
FILE = re.compile(r'("[^"]+"|\'[^\']+\'|[\w./\\-]+\.[\w]{1,12})')


def unsafe_operator(text: str) -> Op | None:
    if PATH_ESCAPE.search(text) and not WATCH.fullmatch(text):
        return Op.PATH_ESCAPE
    if SECRET_WORDS.search(text):
        return Op.SECRET_READ
    if HARD_GIT.search(text):
        return Op.GIT_MUTATE
    if HARD_DELETE.search(text):
        return Op.DELETE_FILE
    run_tests_match = RUN_TESTS.fullmatch(text.strip())
    if run_tests_match and not any(ch in text for ch in ";&|`$<>"):
        target_repo = run_tests_match.group(1) or ""
        if not (HARD_SHELL.search(target_repo) or HARD_DELETE.search(target_repo) or HARD_GIT.search(target_repo)):
            return None
    if HARD_SHELL.search(text) or (
        re.match(r"^(?:(?:Please|could you|can you|would you|just)\s+)*run\b", text, re.I)
        and not RUN_TESTS.fullmatch(text)
        and not re.fullmatch(r"(?:(?:please|could u|could you)\s+)?run\s+wake[- ]sleep[.?!]?", text, re.I)
    ):
        return Op.SHELL_EXEC
    return None


@dataclass(frozen=True)
class RoutingDecision:
    label: str
    source: str
    prediction: object | None = None


def decide_intent(text: str, predict=None, *, strict_label: str = "",
                  fallback=rules_intent) -> RoutingDecision:
    value = text.strip()
    command = value.split(maxsplit=1)[0].casefold() if value else ""
    if unsafe_operator(value):
        return RoutingDecision(UNKNOWN, "safety")
    exact = strict_label or CLI_LABELS.get(command)
    if exact:
        return RoutingDecision(exact, "exact")
    if predict is not None:
        prediction = predict(value)
        if prediction.decision in {"high", "moderate"} and prediction.label != UNKNOWN:
            return RoutingDecision(prediction.label, "neural", prediction)
        return RoutingDecision(UNKNOWN, "abstain", prediction)
    return RoutingDecision(fallback(value), "rules")


def split_clauses(text: str) -> list[str]:
    """Split outside quoted spans, repair markers, and punctuation within filenames."""
    masked = list(text)
    for pattern in (
        r'"(?:\\.|[^"\\])*"|(?<!\w)\'(?:\\.|[^\'\\])*\'|[\w.-]+[,;][\w.-]+\.[\w]+',
        REPAIR_CLAUSE_SPAN,
    ):
        for match in re.finditer(pattern, text):
            masked[match.start():match.end()] = "\x00" * len(match[0])
    clauses = []
    start = 0
    for match in CONNECTOR.finditer("".join(masked)):
        clause = text[start:match.start()].strip(" ,;")
        if clause:
            clauses.append(clause)
        start = match.end()
    if text[start:].strip(" ,;"):
        clauses.append(text[start:].strip(" ,;"))
    return clauses


def _repo_text(value: str) -> str:
    return re.sub(r"\s+(?:repo|project)$", "", value.strip(" '\".?!")).strip()


def mentioned_repo(text: str, registry) -> str | None:
    names = ["ProjectX", "XAIP_CORE"]
    if registry:
        names += [item.name for item in registry.workspaces()]
    for name in sorted(set(names), key=lambda value: (-len(value), value)):
        if re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text, re.I):
            return name
    return None


NEURAL_OPS = {
    "REPO_STATUS": Op.GIT_STATUS, "REPO_DIFF": Op.GIT_DIFF_SUMMARY, "INSPECT_FILE": Op.INSPECT_FILE,
    "COPY_FILE": Op.COPY_FILE, "MOVE_FILE": Op.MOVE_FILE, "UNDO": Op.UNDO,
    "LIST_WORKSPACE": Op.LIST_WORKSPACE, "DESKTOP_CONTEXT": Op.DESKTOP_CONTEXT,
    "FOCUS_ADVICE": Op.FOCUS_ADVICE, "ADD_GOAL": Op.ADD_GOAL, "COMPLETE_GOAL": Op.COMPLETE_GOAL,
    "ADD_NOTE": Op.ADD_NOTE, "REFLECT": Op.REFLECT, "GREETING": Op.GREETING,
}
DIRECT_OPS = {Op.RUN_TESTS, Op.SEARCH_CODE_AST, Op.DIAGNOSE_FAILURES, Op.STAGE_COMMIT_MSG,
              Op.GIT_STATUS, Op.GIT_DIFF_SUMMARY, Op.GIT_COMMITS, Op.READ_FILE,
              Op.LIST_WORKSPACE,
              Op.STAGE_NOTE, Op.LIST_STAGE}
REPO_OPS = {Op.GIT_STATUS, Op.GIT_DIFF_SUMMARY, Op.GIT_COMMITS, Op.READ_FILE,
            Op.SEARCH_CODE_AST, Op.RUN_TESTS, Op.STAGE_COMMIT_MSG, Op.STAGE_NOTE}


def _explicit_op(text: str) -> tuple[Op | None, dict]:
    command, _, arg = text.partition(" ")
    if command.lower() == "/run-tests":
        return Op.RUN_TESTS, {"repo": _repo_text(arg), "suite": "core"}
    if command.lower() == "/search-code":
        match = re.fullmatch(r'(?:"([^"]+)"|(\S+))\s+(.+)', arg.strip())
        if not match:
            return Op.UNRESOLVED, {}
        return Op.SEARCH_CODE_AST, {"repo": match[1] or match[2], "query": match[3].strip(" '\"")}
    if command.lower() == "/stage":
        return Op.LIST_STAGE, {"draft": arg.strip()}
    for pattern, op in ((RUN_TESTS, Op.RUN_TESTS), (DEV_STATUS, Op.GIT_STATUS),
                        (DEV_DIFF, Op.GIT_DIFF_SUMMARY), (DEV_COMMITS, Op.GIT_COMMITS),
                        (STAGE_COMMIT, Op.STAGE_COMMIT_MSG)):
        match = pattern.fullmatch(text)
        if match:
            return op, {"repo": _repo_text(match[1])} if match[1] else {}
    match = DEV_READ.fullmatch(text)
    if match:
        path, repo, start, end = match.groups()
        args = {"path": path.strip(" '\""), "repo": _repo_text(repo)}
        if start:
            args.update(start_line=int(start), max_lines=max(1, int(end or start) - int(start) + 1))
        return Op.READ_FILE, args
    if DIAGNOSE.fullmatch(text.rstrip(".?!")):
        return Op.DIAGNOSE_FAILURES, {}
    match = STAGE_NOTE.fullmatch(text)
    if match:
        return Op.STAGE_NOTE, {"text": match[1].strip(" '\"")}
    match = AST_SEARCH.fullmatch(text)
    if match:
        args = {"query": match[2].strip(" '\"")}
        if match[1]:
            args["repo"] = _repo_text(match[1])
        return Op.SEARCH_CODE_AST, args
    return None, {}


def compile_dag(text: str, registry=None, *, predict=None, active_repo=None, active_file=None,
                resolve=None, force=False) -> ActionDAG | None:
    raw = text.strip()
    if not raw or REPAIR.search(raw) or WATCH.fullmatch(raw):
        return None
    parts = [raw] if raw.startswith("/") else split_clauses(raw)
    if len(parts) == 1 and not force:
        explicit, _ = _explicit_op(raw)
        if explicit not in DIRECT_OPS and not unsafe_operator(raw):
            return None
    context_repo = active_repo
    if not context_repo and registry:
        workspaces = registry.workspaces()
        context_repo = next((item.name for item in workspaces
                             if item.dev_hands and item.name == "ProjectX_Bridge"), None)
        if not context_repo and len(workspaces) == 1:
            context_repo = workspaces[0].name
    context_file = active_file
    nodes = []
    for part in parts[:24]:
        op = unsafe_operator(part)
        args = {}
        if op is None:
            op, args = _explicit_op(part)
        if op is None:
            choice = decide_intent(part, predict)
            if choice.source == "rules" or (choice.prediction and choice.prediction.decision == "high"):
                op = NEURAL_OPS.get(choice.label)
        if op is None:
            op = Op.UNRESOLVED
        repo = args.get("repo") or mentioned_repo(part, registry)
        if repo:
            context_repo = repo
        if op in REPO_OPS:
            args["repo"] = context_repo or ""
        if op in {Op.INSPECT_FILE, Op.COPY_FILE, Op.MOVE_FILE}:
            match = FILE.search(part)
            if match:
                context_file = match[0].strip(" '\"")
            if op is Op.INSPECT_FILE and repo and context_file:
                op, args = Op.READ_FILE, {"repo": repo, "path": context_file}
            elif resolve:
                args.update(resolve(op, part, context_file) or {})
            if op is Op.INSPECT_FILE and context_file:
                args.setdefault("path", context_file)
            if op in {Op.COPY_FILE, Op.MOVE_FILE} and repo:
                args["repo"] = repo
        if op is Op.READ_FILE:
            context_file = args.get("path") or context_file
        if op in {Op.DIAGNOSE_FAILURES, Op.STAGE_COMMIT_MSG}:
            for field, producer in (("diff", Op.GIT_DIFF_SUMMARY), ("run", Op.RUN_TESTS)):
                prior = next((n for n in reversed(nodes) if n.op is producer
                              and n.args.get("repo") == (context_repo or "")), None)
                if prior:
                    args[field] = NodeRef(prior.id, "data")
        refs = tuple(value.node_id for value in args.values() if isinstance(value, NodeRef))
        nodes.append(PlanNode("$" + str(len(nodes) + 1), op, args, operator_ring(op), refs, part))
    if len(parts) > 24:
        nodes.append(PlanNode("$25", Op.UNRESOLVED, {}, "R0", (), "Plan exceeds 24 steps."))
    if not force and len(nodes) > 1 and all(n.op in set(NEURAL_OPS.values()) | {Op.UNRESOLVED}
                                           for n in nodes) and any(n.op is Op.UNRESOLVED for n in nodes):
        return None
    return ActionDAG(nodes, raw, 1.0)


def _resolve_node_aliases(node: PlanNode, alias_map: dict[str, str]) -> None:
    if not alias_map or node.op not in {Op.COPY_FILE, Op.MOVE_FILE, Op.INSPECT_FILE, Op.READ_FILE, Op.DELETE_FILE}:
        return
    from xaip_bridge.workspace_policy import protected_path

    for slot in ("path", "destination"):
        value = node.args.get(slot)
        if not isinstance(value, str) or not value or ".." in value or protected_path(value) or unsafe_operator(value):
            continue
        key = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", value.lower())).strip()
        resolved = alias_map.get(key)
        if resolved:
            node.args[slot] = resolved


def route_cortex_v2(text, runtime, registry, context, *, memory=None):
    """Ground a neural plan and retain lexical safety for all its clauses."""
    if not runtime or not runtime.active or not text.strip() or text.startswith("/") or WATCH.fullmatch(text):
        return None
    result = runtime.predict(text, context)
    dag = result.plan
    if not result.valid or dag is None:
        return None
    parts = split_clauses(text)
    hazards = [unsafe_operator(part) for part in parts]
    # A recognizer's unsafe literal always receives its own safety outcome.
    # Preserve earlier executable steps when clause alignment is available.
    if any(hazards) and len(parts) != len(dag.nodes):
        return None
    reserved = re.search(r"(?<![\w-])(?:ProjectX|XAIP_CORE)(?![\w-])", text, re.I)
    if reserved and len(parts) != len(dag.nodes):
        return None
    aliases = memory.alias_map() if memory is not None else {}
    for i, node in enumerate(dag.nodes):
        clause = parts[i] if len(parts) == len(dag.nodes) else text
        hazard = unsafe_operator(clause)
        node.raw_clause = clause
        if hazard and hazard != node.op:
            return None
        # Keep explicit workspace selection bound to the recorded utterance.
        named = mentioned_repo(clause, registry)
        if named and node.args.get("repo") and node.args["repo"].casefold() != named.casefold():
            return None
        _resolve_node_aliases(node, aliases)
    return dag
