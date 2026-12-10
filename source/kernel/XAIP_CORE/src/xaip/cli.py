"""Persistent, deterministic local command line interface; standard library only."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Optional

from xaip import XAIP, __version__
from xaip.environment.containment import ContainmentZone
from xaip.kernel.kernel import _check_json, normalize_auth_key


class _UsageError(ValueError):
    pass


class _HelpRequested(Exception):
    def __init__(self, help_text):
        self.help_text = help_text


class _VersionRequested(Exception):
    pass


class _VersionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        raise _VersionRequested


class _CommandFailure(RuntimeError):
    def __init__(self, result):
        super().__init__("command did not succeed")
        self.result = result


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)

    def print_help(self, file=None):
        # The exit hook emits help through the same canonical JSON channel.
        pass

    def exit(self, status=0, message=None):
        if status == 0:
            raise _HelpRequested(self.format_help())
        raise _UsageError(message or "invalid arguments")


def _global_options(parser, *, suppress=False):
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--state", default=default, help="local persistent checkpoint path")
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS if suppress else 0)
    parser.add_argument("--auth-key", default=default, help="local checkpoint authentication key")
    parser.add_argument("--zone", default=default, help="existing containment directory")


def _parser():
    parser = _Parser(prog="xaip", description="XAIP local personal assistant")
    parser.add_argument("--version", "-V", action=_VersionAction, nargs=0,
                        help="print the ProjectX release version and exit")
    _global_options(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    companion = commands.add_parser('companion')
    _global_options(companion, suppress=True)
    companion.add_argument('action', choices=('start', 'status', 'pause', 'resume', 'stop', 'talk', 'listen', 'voice-status', 'sleep', 'migrate-recovery'))
    companion.add_argument('text', nargs='?')
    companion.add_argument('--brain-dir', required=True)
    companion.add_argument('--root-dir')
    companion.add_argument('--conversation', default='everyday')
    companion.add_argument('--request-id')
    companion.add_argument('--input-wav')
    companion.add_argument('--output-wav')
    companion.add_argument('--speak', action='store_true')
    companion.add_argument('--push-to-talk', action='store_true')
    companion.add_argument('--timeout-seconds', type=float, default=5)
    companion.add_argument('--plan', action='store_true')
    for name in ("instruct", "say", "observe-code", "self-train", "auto-repair", "consolidate", "compose-doc", "status", "autopilot", "diagnose", "apply-diagnosis", "search", "audit", "autopilot-batch", "compact", "doctor", "sovereign-cycle", "ingest", "ask", "answer", "teach", "wake-sleep", "analyze-tables", "repl", "brain-init", "propose", "cycle", "brain-serve", "mission", "resume-mission", "projectx", "restructure", "undo", "resolve", "correct", "watch-once", "goal-add", "goal-list"):
        command = commands.add_parser(name)
        _global_options(command, suppress=True)
        if name in ('watch-once', 'goal-add', 'goal-list'):
            command.add_argument('brain_dir', help='existing authenticated local brain')
            if name == 'goal-add':
                command.add_argument('name'); command.add_argument('instruction')
                command.add_argument('--target-subdir', required=True)
                command.add_argument('--disabled', action='store_true')
            continue
        if name in ('projectx', 'restructure', 'undo', 'resolve', 'correct'):
            command.add_argument('--brain-dir', required=True)
            command.add_argument('--root-dir')
            command.add_argument('--plan', action='store_true')
            if name in ('projectx', 'restructure'):
                for limit in ('max-bytes', 'max-files', 'max-recovery-bytes', 'max-memory-bytes'):
                    command.add_argument('--' + limit, type=int)
            if name == 'projectx':
                command.add_argument('text')
                command.add_argument('--conversation', help='durable conversation identifier for the selected workspace')
                command.add_argument('--companion', action='store_true', help='opt into personal dialogue and taught meaning')
                command.add_argument('--request-id')
            elif name == 'correct':
                command.add_argument('task_id'); command.add_argument('correction_text')
                command.add_argument('--scope', help='workspace or global for an explicit remembered preference; omitted means task-only')
            elif name == 'restructure':
                command.add_argument('--repair-python', action='store_true')
                command.add_argument('--remove-junk', action='store_true')
                command.add_argument('--deduplicate', action='store_true')
            elif name == 'undo':
                command.add_argument('tx_id'); command.add_argument('--correction', action='store_true'); command.add_argument('--reason', default='')
            else:
                command.add_argument('subject'); command.add_argument('winning_value')
                command.add_argument('--authority'); command.add_argument('--reason', default='')
            continue
        if name in ('cycle','auto-repair','autopilot','doctor','sovereign-cycle','analyze-tables'):
            command.add_argument('--local-proposer', action='store_true',
                                 help='generate bounded local candidates and verify them through System-2')
        if name in ('auto-repair', 'autopilot', 'doctor', 'sovereign-cycle'):
            command.add_argument('--active-inquiry', action='store_true', default=None,
                                 help='pause on disagreement and save a distinguishing input')
        if name in ('autopilot', 'doctor', 'sovereign-cycle'):
            command.add_argument('--analysis-json', help='explicit sources/query request as JSON or a JSON file')
        if name in ('mission','resume-mission'):
            command.add_argument('text', nargs='?')
            command.add_argument('--root-dir')
            command.add_argument('--brain-dir', help='existing authenticated local brain')
            command.add_argument('--mission-id', help='exact stored mission to resume, correct or undo')
            if name == 'mission':
                previews = command.add_mutually_exclusive_group()
                for mode in ('derive', 'plan', 'simulate'):
                    previews.add_argument('--' + mode, action='store_true', help='read-only mission ' + mode)
                actions = command.add_mutually_exclusive_group()
                actions.add_argument('--resume', action='store_true')
                actions.add_argument('--correct', metavar='TEXT', help='correction for the stored mission')
                actions.add_argument('--undo', action='store_true')
                command.add_argument('--scope')
                command.add_argument('--conversation', help='conversation identifier for the selected workspace')
        elif name == 'brain-serve':
            command.add_argument('directory')
            command.add_argument('--port', type=int, default=8765)
            command.add_argument('--self-test', action='store_true',
                                 help='verify all routes on an ephemeral loopback port and exit')
        elif name in ('brain-init','cycle'):
            command.add_argument('directory')
            if name=='cycle':
                command.add_argument('--max-exercises',type=int,default=2)
                command.add_argument('--max-candidates',type=int,default=128)
        elif name=='propose':
            command.add_argument('proposals_file')
        elif name in ("instruct", "say"):
            command.add_argument("text")
        elif name == 'ingest':
            command.add_argument('paths', nargs='+')
            command.add_argument('--campaign', default='knowledge_ingest')
        elif name == 'ask':
            command.add_argument('query', nargs='+')
            command.add_argument('--limit', type=int, default=5)
        elif name == 'analyze-tables':
            command.add_argument('paths', nargs='+')
            query = command.add_mutually_exclusive_group(required=True)
            query.add_argument('--query', help='checked read-only SELECT statement')
            query.add_argument('--spec-file', help='structured analytical query or candidate/examples JSON file')
            command.add_argument('--question')
            command.add_argument('--workspace-root')
            command.add_argument('--max-steps', type=int, default=100000)
            command.add_argument('--max-rows', type=int, default=1000)
        elif name == 'answer':
            command.add_argument('expected')
        elif name == 'teach':
            command.add_argument('example')
            command.add_argument('arrow', nargs='?')
            command.add_argument('canonical', nargs='?')
        elif name == 'wake-sleep':
            command.add_argument('--workspace')
            command.add_argument('--max-exercises', type=int, default=2)
        elif name == "observe-code":
            command.add_argument("path")
        elif name == "self-train":
            command.add_argument("--max-exercises", type=int, default=4)
        elif name == "auto-repair":
            command.add_argument("directory")
            command.add_argument("--task", default="default")
            command.add_argument("--goals-json", help="finite JSON object or JSON file path")
        elif name == "diagnose":
            command.add_argument("directory")
        elif name == "apply-diagnosis":
            command.add_argument("directory")
            command.add_argument("--task", default="diagnosed_repair")
        elif name == "search":
            command.add_argument("query", nargs="+")
            command.add_argument("--kind")
            command.add_argument("--limit", type=int, default=10)
        elif name == "audit":
            command.add_argument("module_path")
        elif name == "compact":
            command.add_argument("--min-reliability", type=float, default=0.5)
        elif name == "autopilot-batch":
            command.add_argument("directories", nargs="+")
            command.add_argument("--campaign", default="batch_campaign")
            command.add_argument("--max-exercises", type=int, default=2)
        elif name in ("doctor", "sovereign-cycle"):
            command.add_argument("directories", nargs="+")
            command.add_argument("--campaign", default="sovereign_cycle")
            command.add_argument("--max-exercises", type=int, default=2)
            command.add_argument("--min-reliability", type=float, default=0.5)
            command.add_argument("--no-report", action="store_true", help="omit the Markdown sovereign report")
        elif name == "autopilot":
            command.add_argument("directory")
            command.add_argument("--project", required=True)
            command.add_argument("--goals-json", help="finite JSON object or JSON file path")
            command.add_argument("--report-path", default="AUTOPILOT_REPORT.md")
            command.add_argument("--max-exercises", type=int, default=4)
            command.add_argument("--step-limit", type=int, default=25)
        elif name == "compose-doc":
            command.add_argument("doc_type")
            command.add_argument("title")
            command.add_argument("--output", help="Markdown output path; relative to --zone when supplied")
    return parser


_PROTECTED_READ = {"project_x", "archive"}
_PROTECTED_WRITE = _PROTECTED_READ | {"xaip_core"}
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"}
_DEVICES.update(f"{prefix}{number}" for prefix in ("com", "lpt") for number in "123456789Â¹Â²Â³")


def _checked_path(value, *, writing=False, directory=False, must_exist=False):
    """Check lexical ancestors before resolution, including junctions and aliases."""
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("path must be nonempty")
    path = Path(value).absolute()
    protected = _PROTECTED_WRITE if writing else _PROTECTED_READ
    for component in path.parts[1:]:
        if (component in (".", "..") or component.rstrip(" .") != component
                or component.casefold() in protected
                or component.split(".", 1)[0].casefold() in _DEVICES
                or any(ord(char) < 32 or char in '<>:"|?*' for char in component)):
            raise PermissionError("unsafe or protected path component")
    missing = False
    for ancestor in reversed((path, *path.parents)):
        try:
            info = ancestor.lstat()
        except FileNotFoundError:
            missing = True
            continue
        if missing:
            raise PermissionError("inconsistent path ancestry")
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise PermissionError("links and reparse points are forbidden")
        if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise PermissionError("special files are forbidden")
        if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
            raise PermissionError("hardlinked files are forbidden")
        if ancestor != path and not stat.S_ISDIR(info.st_mode):
            raise PermissionError("path ancestor must be a directory")
        if ancestor == path and directory != stat.S_ISDIR(info.st_mode):
            raise PermissionError("path must be a directory" if directory else "path must be a regular file")
    if must_exist and missing:
        raise FileNotFoundError("path does not exist")
    resolved = path.resolve(strict=False)
    if writing:
        installation = Path(__file__).resolve().parents[1]
        if resolved == installation or installation in resolved.parents:
            raise PermissionError("writes inside the engine installation are forbidden")
    return resolved


def _make_parents(path):
    for parent in reversed(path.parent.parents):
        _checked_path(parent, writing=True, directory=True)
        if not parent.exists():
            parent.mkdir()
    _checked_path(path.parent, writing=True, directory=True)
    path.parent.mkdir(exist_ok=True)
    _checked_path(path.parent, writing=True, directory=True, must_exist=True)


def _read_json_file(path):
    path = _checked_path(path, must_exist=True)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        opened, current = os.fstat(stream.fileno()), path.lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
            raise PermissionError("JSON file changed while opening")
        data = stream.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("goals JSON exceeds size limit")
    return _json_value(data.decode("utf-8-sig"))


def _json_value(text):
    value = json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError("JSON must be finite")))
    _check_json(value)
    if not isinstance(value, dict):
        raise ValueError("goals JSON must be an object")
    return value


def _goals(value):
    if value is None:
        return None
    text = value.lstrip()
    if text.startswith(("{", "[", '"')) or text in ("NaN", "Infinity", "-Infinity", "null", "true", "false"):
        return _json_value(value)
    return _read_json_file(value)


def _zone(path, seed, auth_key):
    root = _checked_path(path, writing=True, directory=True, must_exist=True)
    # A zone for document snapshots may contain no standard repair inputs.
    # Its inert declarative action is available only through explicit task APIs.
    try:
        return ContainmentZone.from_directory(root, seed=seed, auth_key=auth_key)
    except ValueError as exc:
        if "directory perception requires a .py, .csv, .json or explicit .md goal" not in str(exc):
            raise
        return ContainmentZone(root, {
            "predicates": {"document": {"check": "file_exists", "path": "report.md"}},
            "actions": {"snapshot": [{"op": "raise"}]},
        }, seed=seed, auth_key=auth_key)


def _status(agent):
    from xaip.python_tools import known_concepts, known_tools, valid_mistake_record
    from xaip.language.interface import _relational_records
    from xaip.action.controller import _valid_skill_record
    agent.k.store.verify_integrity()
    mistakes = sum(valid_mistake_record(record) and record["id"] == key
                   for key in agent.k.store.keys("semantic", "MISTAKE|")
                   for record in (agent.k.store.get("semantic", key),))
    skills = sum(_valid_skill_record(agent, record, "relational_skill")
                 for record in _relational_records(agent))
    return {"version": __version__, "state_hash": agent.k.state_hash(), "tick": agent.k.clock,
            "audit_records": agent.k.audit.n, "concepts": len(known_concepts(agent)),
            "tools": len(known_tools(agent)), "rskills": skills, "mistakes": mistakes}


def _save_checkpoint(agent, destination, auth_key):
    destination = _checked_path(destination, writing=True)
    _make_parents(destination)
    # Kernel.checkpoint writes its own .tmp sibling. A private random directory
    # keeps both files outside the installation and away from preexisting links.
    with tempfile.TemporaryDirectory(prefix=".xaip-checkpoint-", dir=destination.parent) as staging:
        staged = Path(staging) / "checkpoint.json"
        agent.checkpoint(staged, auth_key=auth_key)
        _checked_path(destination, writing=True)
        os.replace(staged, destination)


def _write_bytes(path, content):
    destination = _checked_path(path, writing=True)
    _make_parents(destination)
    descriptor, staged = tempfile.mkstemp(prefix=".xaip-document-", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _checked_path(destination, writing=True)
        os.replace(staged, destination)
    finally:
        Path(staged).unlink(missing_ok=True)


def _write_document(path, content):
    _write_bytes(path, content.encode("utf-8"))


def _guard_checkpoint_workspace(options, zone, agent=None):
    if options.command == 'brain-serve' and (options.state is not None or options.zone is not None):
        raise ValueError('brain-serve manages its authenticated checkpoint; omit generic --state and --zone')
    if options.command in ('brain-init','cycle') and options.state is not None:
        root=_checked_path(options.directory,writing=True,directory=True)
        checkpoint=_checked_path(options.state,writing=True)
        if checkpoint.is_relative_to(root):
            raise ValueError('generic --state must remain outside the authenticated brain workspace')
    if options.state is None:
        return
    reports = []
    if options.command == "autopilot":
        reports.append((options.directory, options.report_path))
    elif options.command == "autopilot-batch":
        reports.extend((directory, "AUTOPILOT_REPORT.md") for directory in options.directories)
    elif options.command in ("doctor", "sovereign-cycle"):
        reports.extend((directory, "SOVEREIGN_REPORT.md") for directory in options.directories)
    elif options.command == "audit":
        reports.append((Path(options.module_path).absolute().parent, None))
    elif options.command in ("diagnose", "apply-diagnosis"):
        reports.append((options.directory, None))
    elif options.command in ('instruct', 'say'):
        from xaip.instructions import prepare_clauses
        _, prepared = prepare_clauses(agent, options.text, zone, strict_chain=False)
        if isinstance(prepared, dict):
            prepared = []
        for item in prepared:
            if item is not None and item[0] == "autopilot":
                reports.append((item[1][0], "AUTOPILOT_REPORT.md"))
            elif item is not None and item[0] == "autopilot_batch":
                reports.extend((directory, "AUTOPILOT_REPORT.md") for directory in item[1][0])
            elif item is not None and item[0] == "run_sovereign_cycle":
                reports.extend((directory, "SOVEREIGN_REPORT.md") for directory in item[1][0])
            elif item is not None and item[0] == "audit_module":
                reports.append((Path(item[1][0]).absolute().parent, None))
            elif item is not None and item[0] in ("explain_failure", "apply_repair_plan"):
                reports.append((item[1][0], None))
    state = _checked_path(options.state, writing=True)
    for root, report in reports:
        root = _checked_path(root, writing=True, directory=True, must_exist=True)
        if state.is_relative_to(root):
            if report is None:
                raise ValueError("diagnosis checkpoints must be outside the diagnosed directory")
            raise ValueError("autopilot checkpoints must be outside the project directory")
        if report is not None and state == _checked_path(root / Path(report), writing=True):
            raise ValueError("autopilot report and checkpoint paths must differ")


def _mission_mode(options):
    return next((mode for mode in ('derive', 'plan', 'simulate') if getattr(options, mode, False)), 'execute')


def _mission_action(options):
    if options.command == 'resume-mission' or getattr(options, 'resume', False): return 'resume'
    if getattr(options, 'correct', None) is not None: return 'correct'
    if getattr(options, 'undo', False): return 'undo'
    return 'resume' if getattr(options, 'mission_id', None) and options.text is None else 'execute'


def _mission_record(agent, options):
    mission_id = getattr(options, 'mission_id', None)
    return (agent.k.store.get('working', 'MISSION|' + mission_id) if mission_id else None) or agent.k.store.get('working', 'PENDING_MISSION') or {}


def _run(agent, options, zone):
    _guard_checkpoint_workspace(options, zone, agent)
    if options.command in ('mission','resume-mission') and options.state is not None and _mission_mode(options) == 'execute':
        from xaip.planning.mission_planner import relative_path
        pending=_mission_record(agent, options)
        root=_checked_path(options.root_dir or pending.get('root') or (zone.root if zone else Path.cwd()),writing=True,directory=True,must_exist=True)
        if _mission_action(options) == 'execute':
            if options.text is None: raise ValueError('mission requires a request or --mission-id')
            derived = agent.derive_mission(_json_value(options.text) if options.text.lstrip().startswith('{') else options.text,
                                          root_dir=root, conversation_id=options.conversation)
            if not derived.get('success'): return derived
            spec=derived['spec']
        else: spec=pending.get('spec',{'stages':[{'type':'compose_dossier','output':'MISSION_REPORT.md'}]})
        checkpoint=_checked_path(options.state,writing=True)
        if any(stage['type']=='compose_dossier' and checkpoint==relative_path(root,stage.get('output','MISSION_REPORT.md')) for stage in spec['stages']):
            raise ValueError('mission report and checkpoint paths must differ')
        for stage in spec['stages']:
            sources=stage.get('sources',[])
            if any(checkpoint==relative_path(root,path,exists=True) for path in (sources.values() if isinstance(sources,dict) else sources)):
                raise ValueError('mission input and checkpoint paths must differ')
            if stage['type']=='repair_code' and checkpoint.is_relative_to(relative_path(root,stage['directory'],exists=True,directory=True)):
                raise ValueError('mission checkpoint must be outside the repaired project')
    if options.command in ('mission', 'resume-mission'):
        action, mode = _mission_action(options), _mission_mode(options)
        if action != 'execute' and mode != 'execute': raise ValueError('stored mission actions require execution')
        if options.command == 'mission':
            if options.scope is not None and action != 'correct': raise ValueError('--scope requires --correct')
            if options.conversation is not None and action != 'execute': raise ValueError('--conversation requires a new mission')
        if action == 'resume':
            return agent.resume_mission(None if options.text is None else _json_value(options.text),
                mission_id=options.mission_id, root_dir=options.root_dir, auth_key=options.auth_key)
        if action in ('correct', 'undo'):
            if not options.mission_id: raise ValueError('mission correction and undo require --mission-id')
            if options.text is not None: raise ValueError('stored mission actions do not take a new request')
            return (agent.correct_mission(options.mission_id, options.correct, scope=options.scope)
                    if action == 'correct' else agent.undo_mission(options.mission_id))
        if options.text is None: raise ValueError('mission requires a request or --mission-id')
        if options.mission_id is not None: raise ValueError('a new mission does not take --mission-id')
        if options.scope is not None: raise ValueError('--scope requires --correct')
        text=options.text
        mission=_json_value(text) if text.lstrip().startswith('{') else text
        context = getattr(agent, '_projectx_context', None) or {}
        root = options.root_dir or (zone.root if zone else None) or context.get('brain_root')
        return agent.pursue_mission(mission, root_dir=root, auth_key=options.auth_key,
                                   mode=mode, conversation_id=options.conversation)
    command = options.command
    if command=='brain-init':
        return agent.init_brain_workspace(options.directory,auth_key=options.auth_key)
    if command=='cycle':
        return agent.run_brain_cycle(options.directory,max_exercises=options.max_exercises,
                                    max_candidates=options.max_candidates,auth_key=options.auth_key,
                                    use_local_proposer=options.local_proposer)
    if command=='brain-serve':
        from xaip.cognition.brain_server import serve_brain, self_test
        if options.self_test:
            return self_test(options.directory,auth_key=options.auth_key)
        return serve_brain(options.directory,port=options.port,auth_key=options.auth_key)
    if command=='propose':
        from xaip.cognition.system1_bridge import read_proposals
        return agent.propose_batch(read_proposals(options.proposals_file))
    if command == 'ingest':
        return agent.ingest_knowledge(options.paths, campaign_name=options.campaign)
    if command == 'ask':
        return agent.query_knowledge(' '.join(options.query), options.limit)
    if command == 'analyze-tables':
        sources = [_checked_path(p, must_exist=True) for p in options.paths]
        task = options.query if options.query is not None else _goals(options.spec_file)
        root = None if options.workspace_root is None else _checked_path(options.workspace_root, directory=True, must_exist=True)
        return agent.analyze_tables(sources, task, question=options.question, root=root,
                                    max_steps=options.max_steps, max_rows=options.max_rows,
                                    **({'use_local_proposer': True} if options.local_proposer else {}))
    if command == "answer":
        try:
            expected = json.loads(options.expected)
        except json.JSONDecodeError:
            expected = options.expected
        return agent.resolve_inquiry(expected)
    if command == 'teach':
        if options.arrow == '->' and options.canonical is not None:
            return agent.teach_phrase(options.example, options.canonical)
        from xaip.language.phrases import parse_teaching
        parsed = parse_teaching('teach ' + options.example)
        if parsed is None or options.arrow is not None or options.canonical is not None:
            raise ValueError('teach requires "example" -> "canonical"')
        return agent.teach_phrase(*parsed)
    if command == "wake-sleep":
        return agent.wake_sleep_cycle(dict(max_exercises=options.max_exercises,
            **({} if options.workspace is None else {'workspace': options.workspace})))
    if command == "instruct":
        return agent.instruct(options.text, zone=zone)
    if command == "say":
        return agent.say(options.text)
    if command == "observe-code":
        return agent.observe_code(_checked_path(options.path, must_exist=True))
    if command == "self-train":
        return agent.self_train(options.max_exercises)
    if command == "diagnose":
        root = _checked_path(options.directory, directory=True, must_exist=True)
        return agent.explain_failure(root, auth_key=options.auth_key)
    if command == "apply-diagnosis":
        root = _checked_path(options.directory, writing=True, directory=True, must_exist=True)
        return agent.apply_repair_plan(root, options.task, auth_key=options.auth_key)
    if command == "search":
        return agent.search_memory(" ".join(options.query), options.kind, options.limit)
    if command == "audit":
        return agent.audit_module(_checked_path(options.module_path, must_exist=True))
    if command == "compact":
        return agent.compact_memory(options.min_reliability)
    if command == "autopilot-batch":
        directories = [_checked_path(directory, writing=True, directory=True, must_exist=True)
                       for directory in options.directories]
        return agent.autopilot_batch(directories, options.campaign, options.max_exercises,
                                     auth_key=options.auth_key)
    if command in ("doctor", "sovereign-cycle"):
        directories = [_checked_path(directory, writing=True, directory=True, must_exist=True)
                       for directory in options.directories]
        return agent.run_sovereign_cycle(directories, options.campaign,
                                         max_exercises=options.max_exercises,
                                         min_reliability=options.min_reliability,
                                         report_path=None if options.no_report else "SOVEREIGN_REPORT.md",
                                         auth_key=options.auth_key,
                                         **({'use_local_proposer': True} if options.local_proposer else {}),
                                         **({} if options.analysis_json is None else {'table_analysis': _goals(options.analysis_json)}),
                                         **({} if options.active_inquiry is None else
                                            {'active_inquiry': options.active_inquiry}))
    if command == "auto-repair":
        root = _checked_path(options.directory, writing=True, directory=True, must_exist=True)
        return agent.auto_repair_directory(root, options.task, goals=_goals(options.goals_json),
                                           auth_key=options.auth_key, rollback_on_failure=True,
                                           **({'use_local_proposer': True} if options.local_proposer else {}),
                                           **({} if options.active_inquiry is None else
                                              {'active_inquiry': options.active_inquiry}))
    if command == "autopilot":
        root = _checked_path(options.directory, writing=True, directory=True, must_exist=True)
        return agent.autopilot(root, options.project, goals=_goals(options.goals_json),
                               max_exercises=options.max_exercises, step_limit=options.step_limit,
                               report_path=options.report_path, auth_key=options.auth_key,
                               rollback_on_failure=True,
                               **({'use_local_proposer': True} if options.local_proposer else {}),
                               **({} if options.analysis_json is None else {'table_analysis': _goals(options.analysis_json)}),
                               **({} if options.active_inquiry is None else
                                  {'active_inquiry': options.active_inquiry}))
    if command == "consolidate":
        return agent.consolidate()
    if command == "compose-doc":
        output = None
        if options.output is not None:
            if Path(options.output).suffix.lower() != ".md":
                raise ValueError("document output must be a Markdown path")
            raw = Path(options.output)
            output = _checked_path(zone.root / raw if zone is not None and not raw.is_absolute() else raw, writing=True)
            if options.state is not None and output == _checked_path(options.state, writing=True):
                raise ValueError("document output and checkpoint paths must differ")
            if zone is not None:
                try:
                    relative = output.relative_to(zone.root).as_posix()
                except ValueError as exc:
                    raise PermissionError("document output escapes containment zone") from exc
                return agent.compose_document(options.doc_type, options.title, zone=zone, output_path=relative)
        result = agent.compose_document(options.doc_type, options.title, zone=zone)
        if output is not None:
            _write_document(output, result["content"])
        return result
    return _status(agent)


def _print(value):
    print(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False), flush=True)


def _error(exc):
    result = {"success": False, "error": {"type": type(exc).__name__.lstrip("_"), "message": str(exc)}}
    if isinstance(exc, _CommandFailure):
        result["result"] = exc.result
    return result


def _turn_tokens(text):
    """Tokenize a local command while retaining Windows path backslashes."""
    words, current, quote, index, started = [], [], None, 0, False
    while index < len(text):
        char = text[index]
        if quote:
            if char == '\\' and index + 1 < len(text) and text[index + 1] == quote:
                current.append(quote)
                index += 2
                continue
            if char == quote:
                quote = None
            else:
                current.append(char)
        elif char in '\"\'':
            quote, started = char, True
        elif char.isspace():
            if started:
                words.append(''.join(current))
                current, started = [], False
        else:
            current.append(char)
            started = True
        index += 1
    if quote:
        raise ValueError("unbalanced command quote")
    if started:
        words.append(''.join(current))
    return words


def _turn_options(agent, line, zone, state_path, auth_key, zone_path):
    from xaip.instructions import normalize_conversational_clause, split_clauses, compile_clause
    normalized = normalize_conversational_clause(line)
    clauses = split_clauses(normalized)
    chained = len(clauses) > 1
    prepared = [compile_clause(clause, zone, chained) for clause in clauses]
    if chained or prepared[0] is not None:
        options = _parser().parse_args(["instruct", line])
    else:
        words = _turn_tokens(normalized)
        commands = {"status", "self-train", "consolidate", "observe-code", "say", "instruct", "auto-repair", "compose-doc", "autopilot", "diagnose", "apply-diagnosis", "search", "audit", "autopilot-batch", "compact", "doctor", "sovereign-cycle", "ingest", "ask", "answer", "teach", "wake-sleep", "analyze-tables", "repl"}
        if words and words[0] in commands:
            if words[0] == "repl":
                raise ValueError("nested REPL sessions are unsupported")
            if any(word.split("=", 1)[0] in {"--state", "--seed", "--auth-key", "--zone"} for word in words):
                raise ValueError("REPL session options cannot change inside a turn")
            options = _parser().parse_args(words)
        else:
            options = _parser().parse_args(["instruct", line])
    options.state, options.auth_key = state_path, auth_key
    options.zone, options.seed = zone_path, agent.k.seed
    return options


def _missing_parents(path):
    missing = []
    parent = path.parent
    while not parent.exists():
        _checked_path(parent, writing=True, directory=True)
        missing.append(parent)
        parent = parent.parent
    return missing


def _capture_turn(agent, options, zone):
    from xaip.instructions import capture_agent, split_clauses, compile_clause
    zones, outputs = [], []
    if zone is not None:
        zones.append(zone)
    directories = []
    if options.command=='brain-init':
        root=_checked_path(options.directory,writing=True,directory=True)
        existed=root.exists()
        if existed and any(root.iterdir()): raise ValueError('brain initialization requires an empty directory')
        outputs.append((root,{'brain_init_directory':existed},_missing_parents(root)))
    elif options.command in ('mission','resume-mission') and _mission_mode(options) == 'execute':
        from xaip.planning.mission_planner import _zone as mission_zone
        pending=_mission_record(agent, options)
        root=options.root_dir or (pending.get('root') if _mission_action(options) != 'execute' else None) or (zone.root if zone else Path.cwd())
        zones.append(mission_zone(_checked_path(root,writing=True,directory=True,must_exist=True)))
    elif options.command=='propose':
        from xaip.cognition.system1_bridge import read_proposals
        directories.extend(p['root_dir'] for p in read_proposals(options.proposals_file)
            if isinstance(p,dict) and p.get('kind')=='multifile_patch' and isinstance(p.get('root_dir'),str))
    elif options.command in ("auto-repair", "autopilot", "apply-diagnosis", "cycle"):
        directories.append(options.directory)
    elif options.command in ("autopilot-batch", "doctor", "sovereign-cycle"):
        directories.extend(options.directories)
    elif options.command == 'answer':
        pending = agent.k.store.get('working', 'PENDING_INQUIRY')
        if isinstance(pending, dict) and pending.get('status') == 'pending' and pending.get('workspace'):
            directories.append(pending['workspace']['root'])
    elif options.command == 'wake-sleep' and options.workspace is not None:
        directories.append(options.workspace)
    elif options.command in ('instruct', 'say'):
        from xaip.instructions import prepare_clauses
        _, prepared = prepare_clauses(agent, options.text, zone, strict_chain=False)
        if isinstance(prepared, dict):
            prepared = []
        directories.extend(args[0] for operation, args in (item for item in prepared if item is not None)
                           if operation in ("auto_repair_directory", "autopilot", "apply_repair_plan"))
        for operation, args in (item for item in prepared if item is not None):
            if operation in ("autopilot_batch", "run_sovereign_cycle"):
                directories.extend(args[0])
    for directory in directories:
        candidate = _zone(directory, agent.k.seed, options.auth_key)
        if all(candidate.root != item.root for item in zones):
            zones.append(candidate)
    snapshots = []
    for item in zones:
        metadata = copy.deepcopy(item.__dict__)
        snapshot = item.snapshot_zone()
        item._snapshot_seq = metadata["_snapshot_seq"]
        snapshots.append((item, metadata, snapshot))
    if options.command == "compose-doc" and options.output is not None:
        raw = Path(options.output)
        destination = _checked_path(zone.root / raw if zone is not None and not raw.is_absolute() else raw, writing=True)
        outputs.append((destination, destination.read_bytes() if destination.exists() else None,
                        _missing_parents(destination)))
    missing_state = []
    if options.state is not None:
        checkpoint = _checked_path(options.state, writing=True)
        missing_state = _missing_parents(checkpoint)
        # Checkpoint replacement may precede a cleanup or output failure. It is
        # part of the turn's outputs and must roll back with every project.
        outputs.append((checkpoint, checkpoint.read_bytes() if checkpoint.exists() else None, []))
    return capture_agent(agent), snapshots, outputs, missing_state


def _restore_turn(agent, saved):
    from xaip.instructions import restore_agent
    state, snapshots, outputs, missing_state = saved
    failures = []
    for zone, metadata, snapshot in reversed(snapshots):
        try:
            zone._min_valid_seq = metadata["_min_valid_seq"]
            zone.restore_zone(snapshot)
            zone.__dict__.clear()
            zone.__dict__.update(metadata)
        except Exception as exc:
            failures.append(exc)
    for destination, original, directories in outputs:
        try:
            if isinstance(original,dict) and 'brain_init_directory' in original:
                destination=_checked_path(destination,writing=True,directory=True)
                if destination.exists():
                    from xaip.cognition.brain_workspace import _zone as brain_zone
                    files,folders=brain_zone(destination)._scan()
                    for name in files:
                        _checked_path(destination/name,writing=True,must_exist=True).unlink()
                    for name in sorted(folders,key=lambda n:len(Path(n).parts),reverse=True):
                        _checked_path(destination/name,writing=True,directory=True,must_exist=True).rmdir()
                    if not original['brain_init_directory']: destination.rmdir()
                for directory in directories:
                    if directory.exists(): _checked_path(directory,writing=True,directory=True,must_exist=True).rmdir()
                continue
            destination = _checked_path(destination, writing=True)
            if original is None:
                destination.unlink(missing_ok=True)
            elif not destination.exists() or destination.read_bytes() != original:
                _write_bytes(destination, original)
            for directory in directories:
                if directory.exists():
                    _checked_path(directory, writing=True, directory=True, must_exist=True).rmdir()
        except Exception as exc:
            failures.append(exc)
    for directory in missing_state:
        try:
            if directory.exists():
                _checked_path(directory, writing=True, directory=True, must_exist=True).rmdir()
        except Exception as exc:
            failures.append(exc)
    restore_agent(agent, state)
    if failures:
        raise RuntimeError("REPL rollback could not restore every workspace and output") from failures[0]


def run_repl(agent, lines, state_path=None, auth_key=None, zone_path=None) -> list[dict]:
    """Execute deterministic JSONL turns, committing only successful mutations."""
    if not isinstance(agent, XAIP):
        raise TypeError("REPL requires an XAIP agent")
    if agent._ep is not None or agent._state in ("stepped", "acted"):
        raise RuntimeError("REPL cannot run during an episode or pending action")
    agent.k.store.verify_integrity()
    normalize_auth_key(auth_key)
    state = None if state_path is None else _checked_path(state_path, writing=True)
    if state is not None and state.exists():
        # Direct callers receive the same authentication gate as CLI restore.
        XAIP.restore(state, auth_key=auth_key)
    zone = None if zone_path is None else _zone(zone_path, agent.k.seed, auth_key)
    if isinstance(lines, str):
        lines = lines.splitlines()
    results = []
    for line in lines:
        saved = None
        try:
            if not isinstance(line, str):
                raise TypeError("REPL turns must be text")
            if not line.strip():
                continue
            if line.strip().lower() in ("exit", "quit", ":q"):
                break
            options = _turn_options(agent, line, zone, state, auth_key, zone_path)
            saved = _capture_turn(agent, options, zone)
            before = agent.k.full_hash()
            result = _run(agent, options, zone)
            _check_json(result)
            if isinstance(result, dict) and result.get("success") is False and result.get('status') != 'ambiguous':
                raise _CommandFailure(result)
            if isinstance(result, dict) and result.get("status") == "unparsed":
                raise ValueError("unsupported REPL instruction")
            if agent._ep is not None or agent._state in ("stepped", "acted"):
                raise RuntimeError("REPL turn left an episode or pending action")
            if state is not None and agent.k.full_hash() != before:
                _save_checkpoint(agent, state, auth_key)
            _print(result)
        except _HelpRequested as exc:
            result = {"help": exc.help_text}
            _print(result)
        except BaseException as exc:
            if saved is not None:
                try:
                    _restore_turn(agent, saved)
                except Exception as rollback:
                    exc = rollback
            if not isinstance(exc, Exception):
                raise
            result = _error(exc)
            _print(result)
        results.append(copy.deepcopy(result))
    return results


def main(argv: Optional[list[str]] = None) -> int:
    """Run one local command and commit a checkpoint only after success."""
    saved = None
    try:
        options = _parser().parse_args(argv)
        if options.command == 'companion':
            if options.state is not None or options.zone is not None or options.auth_key is not None:
                raise ValueError('companion commands use their explicit local brain binding')
            from xaip import computer_tools
            if options.speak and not options.output_wav: raise ValueError('--speak requires --output-wav')
            if options.plan and (options.output_wav or options.speak): raise ValueError('a preview does not write spoken output')
            if options.output_wav and _checked_path(options.output_wav).exists(): raise ValueError('spoken output already exists')
            if options.output_wav:
                output = _checked_path(options.output_wav, writing=True)
                if output.suffix.casefold() != '.wav': raise ValueError('spoken output requires a .wav destination')
                _checked_path(output.parent, writing=True, directory=True, must_exist=True)
                for parent in output.parents:
                    if (parent / '.brain-key').is_file():
                        from xaip.cognition.brain_workspace import check_brain_capacity
                        check_brain_capacity(parent, {output.name: 960044}, temporary_files=1)
                        break
            if options.action == 'migrate-recovery':
                if options.plan: raise ValueError('migration requires writable authenticated opening')
                result = XAIP.migrate_brain_recovery(options.brain_dir)
                _print(result); return 0 if result.get('success') else 1
            if options.action == 'voice-status':
                result = computer_tools.speech_status()
            else:
                agent = XAIP.open_brain(options.brain_dir, read_only=options.plan or options.action == 'status')
                if options.action in ('start', 'status', 'pause', 'resume', 'stop'):
                    if options.plan and options.action != 'status': raise ValueError('lifecycle changes require writable opening')
                    result = agent.companion(options.action, brain_dir=options.brain_dir)
                elif options.action == 'sleep':
                    if options.plan: raise ValueError('sleep requires writable opening')
                    result = agent.companion_consolidate()
                else:
                    text = options.text
                    recognition = None
                    if options.action == 'listen' or options.input_wav or options.push_to_talk:
                        from xaip.cognition.companion import active_speech_phrases
                        recognition = computer_tools.speech_recognize(options.input_wav,
                            timeout_seconds=options.timeout_seconds, push_to_talk=options.push_to_talk,
                            root_dir=options.root_dir, active_phrases=active_speech_phrases(agent))
                        if recognition.get('status') != 'recognized' or recognition.get('confidence', 0) < 0.8:
                            _print(dict(recognition, success=False, verified_success=False,
                                        response='Please repeat or type the request so I can check its meaning.'))
                            return 1
                        text = recognition['text']
                    if not text: raise ValueError('talk requires text; listen requires a WAV or explicit push-to-talk')
                    if options.plan and options.output_wav: raise ValueError('a preview does not write spoken output')
                    result = agent.projectx(text, root_dir=options.root_dir, companion=True,
                        conversation_id=options.conversation, mode='plan' if options.plan else 'execute',
                        **({'request_id': options.request_id} if options.request_id else {}))
                    if recognition: result['recognition'] = recognition
                    if options.output_wav:
                        try:
                            result['speech'] = computer_tools.speech_synthesize(result['response'], options.output_wav)
                            if options.speak: result['playback'] = computer_tools.speech_play(options.output_wav)
                            result['voice_success'] = result['speech'].get('status') == 'synthesized'
                        except Exception as error:
                            result['voice_success'] = False
                            result['speech'] = {'status': 'failed', 'message': str(error)}
                            result['voice_message'] = 'The verified task receipt is retained; spoken output failed.'
            _check_json(result); _print(result)
            return 0 if result.get('success') is not False else 1
        if options.command in ('mission', 'resume-mission') and options.brain_dir is not None:
            if options.state is not None or options.zone is not None or options.auth_key is not None:
                raise ValueError('bound mission commands use their explicit local brain binding')
            agent = XAIP.open_brain(options.brain_dir, read_only=_mission_mode(options) != 'execute')
            result = _run(agent, options, None)
            _check_json(result); _print(result)
            return 0 if result.get('success') is not False or result.get('status') in ('pending_inquiry', 'pending_checkpoint') else 1
        if options.command in ('watch-once', 'goal-add', 'goal-list'):
            if options.state is not None or options.zone is not None or options.auth_key is not None:
                raise ValueError('standing goal commands use their explicit local brain binding')
            agent = XAIP.open_brain(options.brain_dir, read_only=options.command == 'goal-list')
            if options.command == 'watch-once': result = agent.run_watch_cycle(options.brain_dir)
            elif options.command == 'goal-add':
                result = agent.add_standing_goal(options.name, options.instruction,
                    target_subdir=options.target_subdir, enabled=not options.disabled)
            else: result = {'status': 'ok', 'success': True, 'goals': agent.list_standing_goals()}
            _check_json(result); _print(result)
            return 0 if result.get('success') is not False else 1
        if options.command in ('projectx', 'restructure', 'undo', 'resolve', 'correct'):
            if options.state is not None or options.zone is not None or options.auth_key is not None:
                raise ValueError('ProjectX commands use their explicit local brain binding')
            agent = XAIP.open_brain(options.brain_dir, read_only=options.plan)
            bounded = {key: getattr(options, key) for key in ('max_bytes', 'max_files', 'max_recovery_bytes', 'max_memory_bytes') if getattr(options, key, None) is not None}
            if options.command == 'projectx': result = agent.projectx(options.text, root_dir=options.root_dir, mode='plan' if options.plan else 'execute', conversation_id=options.conversation, companion=options.companion, **dict(bounded, **({'request_id': options.request_id} if options.request_id else {})))
            elif options.command == 'correct':
                result = (agent.projectx('correct task: ' + options.task_id + ' => ' + options.correction_text, mode='plan')
                          if options.plan else agent.correct_task(options.task_id, options.correction_text, scope=options.scope))
            elif options.command == 'restructure':
                if options.root_dir is None: raise ValueError('restructure requires --root-dir')
                result = agent.restructure_directory(options.root_dir, repair_python=options.repair_python, remove_junk=options.remove_junk, deduplicate=options.deduplicate, mode='plan' if options.plan else 'execute', **bounded)
            elif options.command == 'undo':
                if options.plan: raise ValueError('undo requires writable execution')
                result = agent.undo(options.tx_id, correction=options.correction, reason=options.reason)
            else:
                if options.plan: raise ValueError('resolve requires writable execution')
                if options.winning_value.startswith(('"', '[', '{')) or options.winning_value in ('true', 'false', 'null'):
                    winning = json.loads(options.winning_value)
                else:
                    from xaip.cognition.projectx_runtime import ground_resolution_value
                    winning = ground_resolution_value(agent, options.subject, options.winning_value, options.authority)
                result = agent.resolve_contradiction(options.subject, winning, options.authority, options.reason)
            _check_json(result); _print(result)
            return 0 if result.get('success') is not False else 1
        normalize_auth_key(options.auth_key)
        state = None if options.state is None else _checked_path(options.state, writing=True)
        agent = XAIP.restore(state, auth_key=options.auth_key) if state is not None and state.exists() else XAIP(options.seed)
        if options.command == "repl":
            run_repl(agent, sys.stdin, state_path=state, auth_key=options.auth_key, zone_path=options.zone)
            return 0
        zone = None if options.zone is None else _zone(options.zone, agent.k.seed, options.auth_key)
        preview = options.command == 'mission' and _mission_mode(options) != 'execute'
        if not preview and (state is not None or options.command in ('cycle','brain-init','propose')):
            saved = _capture_turn(agent, options, zone)
        result = _run(agent, options, zone)
        _check_json(result)
        if isinstance(result, dict) and result.get("success") is False and result.get('status') not in ('ambiguous','pending_inquiry','pending_checkpoint'):
            raise _CommandFailure(result)
        if state is not None and not preview:
            if agent._ep is not None or agent._state in ("stepped", "acted"):
                raise RuntimeError("cannot checkpoint during an episode or pending action")
            _save_checkpoint(agent, state, options.auth_key)
        _print(result)
        return 0
    except _VersionRequested:
        print("ProjectX (XAIP_CORE) " + __version__)
        return 0
    except _HelpRequested as exc:
        _print({"help": exc.help_text})
        return 0
    except BaseException as exc:
        if saved is not None:
            try:
                _restore_turn(agent, saved)
            except Exception as rollback:
                exc = rollback
        if not isinstance(exc, Exception):
            raise
        _print(_error(exc))
        return 2 if isinstance(exc, _UsageError) else 1


if __name__ == "__main__":
    sys.exit(main())
