"""WORLD_MODEL + RULES. Pure functions of the store (owns no namespace); derived caches are rebuilt from the store.

Semantic records read here (written only by LEARNING):
  T|<node>|<label>  content {"next": {node: count}, "n": int}            observed transition beliefs
  R|<RULE>          content {"conf": int, "disc": int, "n": int}         structural rule beliefs (Beta(1,1))
  P|<a>|<b>         content {"count": int}                                inverse-label pairing evidence
Rules (hypotheses, validated only by prediction tests on the FIRST observation of each (node,label)):
  INV   T(s,a) = x  if T(x, inv(a)) = s          (inv from round-trip pairings)
  COMM  T(s,a) = y  if T(z,b)=s, T(z,a)=x, T(x,b)=y
  IDEM  T(s,a) = s  if T(z,a)=s for some z       (distractor)
  FIX   T(s,a) = s                               (distractor)
Rule predictions use observed facts only (never inferred edges): no circular self-confirmation.
Opt-in real-time revision checks also test frozen pre-revision predictions
when an existing transition's non-self argmax changes (via LEARNING).
"""
from __future__ import annotations

import hashlib
import ast
import copy
from typing import Dict, List, Optional, Tuple

from xaip.kernel.kernel import canon, sha

RULES = ("INV", "COMM", "IDEM", "FIX")
INFER_RULES = ("INV", "COMM")  # rules allowed to generate inferred edges (distractors can be believed, never used)


def simulate_mission_stage(before, observed, *, refreshable=False,allow_new_selection=False):
    """Predict whether a pinned stage can proceed, refresh, or must checkpoint.

    Inputs are bounded facade observations. Identity or owner target changes
    never become authorization through replanning; read-only source refresh is
    the only automatic adaptation this pure comparison permits.
    """
    if (not isinstance(before,dict) or not isinstance(observed,dict) or type(refreshable) is not bool
            or type(allow_new_selection) is not bool):
        raise ValueError('invalid mission stage observation')
    if len(canon(before))+len(canon(observed))>4*1024*1024:
        raise ValueError('mission stage observations exceed bounded working set')
    risks=[]
    if before.get('root_identity')!=observed.get('root_identity'):
        risks.append({'kind':'root_identity','reason':'selected workspace identity changed'})
    targets=before.get('targets',{});actual=observed.get('targets',{})
    sources=before.get('sources',{});current=observed.get('sources',{})
    additions=set(current)-set(sources)
    growth=(allow_new_selection and bool(additions) and set(sources)<=set(current)
            and all(sources[p]==current[p] for p in sources)
            and all(targets[p]==actual.get(p) for p in targets)
            and all(path in additions or actual[path] is None for path in set(actual)-set(targets)))
    changed_targets=sorted(path for path in set(targets)|set(actual) if targets.get(path)!=actual.get(path)
                           and not (growth and path in additions and path not in targets))
    if changed_targets:
        risks.append({'kind':'owner_target_changed','paths':changed_targets,'reason':'mutation target bytes or identity changed'})
    changed_sources=sorted(path for path in set(sources)|set(current) if sources.get(path)!=current.get(path))
    if changed_sources and not (refreshable or growth):
        risks.append({'kind':'stale_source','paths':changed_sources,'reason':'selected source bytes or identity changed'})
    status='checkpoint' if risks else 'replan' if changed_sources else 'safe'
    return {'schema':'projectx-mission-stage-counterfactual-v1','status':status,
            'safe_to_execute':status=='safe','changed_sources':changed_sources,
            'changed_targets':changed_targets,'blocking_risks':risks,
            'selection_growth':growth,
            'prediction_hash':hashlib.sha256(canon([before,observed,refreshable,allow_new_selection,status]).encode()).hexdigest()}


def predicate_delta(before, after):
    """Exact sorted changes between two complete predicate vectors."""
    if not before or not after or set(before) != set(after):
        return None
    return [[name, before[name], after[name]] for name in sorted(before) if before[name] != after[name]]


def goal_signature(before, after):
    delta = predicate_delta(before, after)
    return sha(canon([[name, new] for name, _, new in delta])) if delta else None


def _canon_edges(edges) -> str:
    """Deterministic digest of a (s, a) -> t edge map: sorts entries, hashes the canonical text."""
    body = ";".join(f"{s}|{a}|{t}" for (s, a), t in sorted(edges.items()))
    return hashlib.sha256(body.encode()).hexdigest()


def argmax_next(content: dict, node: str, slip_resilient: bool = False) -> str:
    """Choose a deterministic outcome, optionally prioritizing observed moves.

    A stationary slip is evidence about execution frequency, not evidence that
    an already observed moving destination should disappear from the graph.
    The original counts remain available for empirical confidence.
    """
    outcomes = content["next"].items()
    if slip_resilient:
        moving = [(dst, count) for dst, count in outcomes if dst != node]
        if moving:
            outcomes = moving
    # max count; ties broken toward a non-self outcome, then lexicographically (deterministic)
    return max(outcomes, key=lambda kv: (kv[1], kv[0] != node, kv[0]))[0]


def rule_mean(c: Optional[dict]) -> float:
    if not c:
        return 0.5
    return (1 + c["conf"]) / (2 + c["conf"] + c["disc"])


class WorldModel:
    def __init__(self, kernel):
        self.k = kernel
        self._ver = None

    # ------------------------------------------------------------------ derived structures
    def _refresh(self):
        v = (id(self.k.store.data["semantic"]), self.k.store.ver["semantic"],
             self.k.config["slip_resilient_model"])
        if v == self._ver:
            return
        self._ver = v
        d = self.k.store.data["semantic"]
        self.facts: Dict[Tuple[str, str], str] = {}
        self.pred: Dict[Tuple[str, str], List[str]] = {}
        self.nodes, self.labels = set(), set()
        self.pairs: Dict[str, Tuple[str, int]] = {}
        self.rules = {r: d.get(f"R|{r}", {}).get("content") for r in RULES}
        for key, rec in d.items():
            if key.startswith("T|"):
                _, s, a = key.split("|")
                t = argmax_next(rec["content"], s, self.k.config["slip_resilient_model"])
                self.nodes.add(s)
                self.nodes.update(rec["content"]["next"])
                self.labels.add(a)
                if t != s:
                    self.facts[(s, a)] = t
                    self.pred.setdefault((t, a), []).append(s)
            elif key.startswith("P|"):
                _, a, b = key.split("|")
                cnt = rec["content"]["count"]
                cur = self.pairs.get(a)
                if cur is None or (cnt, b) > (cur[1], cur[0]):
                    self.pairs[a] = (b, cnt)
        for v_ in self.pred.values():
            v_.sort()
        self._inferred = None
        # Bug 3 fix: structural digest over the actual observed edges, not just a count. Any change to an
        # edge destination changes topology_version (no false collisions). Inferred edges are a pure
        # function of facts + rule beliefs, so digesting facts is sufficient and avoids recomputation.
        self.topology_version = "F:" + _canon_edges(self.facts)

    def usable(self, rule: str) -> bool:
        self._refresh()
        c = self.rules.get(rule)
        return bool(c) and c["n"] >= self.k.config["rule_usable_n"] and rule_mean(c) >= self.k.config["rule_usable_mean"]

    def rule_predictions(self, s: str, a: str) -> Dict[str, str]:
        """What each rule predicts for T(s,a) from observed facts (before observing it)."""
        self._refresh()
        out = {}
        inv = self.pairs.get(a)
        if inv is not None:
            xs = self.pred.get((s, inv[0]))
            if xs:
                out["INV"] = xs[0]
        for b in sorted(self.labels):
            if b == a or "COMM" in out:
                continue
            for z in self.pred.get((s, b), []):
                x = self.facts.get((z, a))
                y = self.facts.get((x, b)) if x is not None else None
                if y is not None:
                    out["COMM"] = y
                    break
        if self.pred.get((s, a)):
            out["IDEM"] = s
        out["FIX"] = s
        return out

    def inferred(self) -> Dict[Tuple[str, str], dict]:
        self._refresh()
        if self._inferred is not None:
            return self._inferred
        inf = {}
        if self.k.config["use_rules"]:
            use = [r for r in INFER_RULES if self.usable(r)]
            if use:
                d = self.k.store.data["semantic"]
                for s in sorted(self.nodes):
                    for a in sorted(self.labels):
                        if f"T|{s}|{a}" in d:
                            continue
                        preds = self.rule_predictions(s, a)
                        for r in use:
                            if r in preds and preds[r] != s:
                                inf[(s, a)] = {"next": preds[r], "rule": r, "p": rule_mean(self.rules[r])}
                                break
        self._inferred = inf
        return inf

    # ------------------------------------------------------------------ public
    def state_predicates(self, node):
        rec = self.k.store.get("semantic", f"STATE_PRED|{node}")
        if (rec is None or "invalidated" in rec["relations"] or "superseded_by" in rec["relations"]):
            return None
        return dict(rec["content"]["predicates"])

    def known_nodes(self):
        self._refresh()
        return set(self.nodes)

    def predict(self, s: str, a: str, use_inferred: bool = True) -> dict:
        rec = self.k.store.get("semantic", f"T|{s}|{a}")
        if rec is not None:
            c = rec["content"]
            t = argmax_next(c, s, self.k.config["slip_resilient_model"])
            p = c["next"][t] / c["n"]
            return {"next": t, "p": p, "source": "observed", "uncertainty": 1.0 - p, "evidence": [rec["id"]]}
        if use_inferred:
            e = self.inferred().get((s, a))
            if e is not None:
                return {"next": e["next"], "p": e["p"], "source": "inferred", "uncertainty": 1.0 - e["p"],
                        "evidence": [f"R|{e['rule']}"], "rule": e["rule"]}
        return {"next": None, "p": 0.0, "source": "unknown", "uncertainty": 1.0, "evidence": []}

    def edges_from(self, s: str, use_inferred: bool = True):
        """Usable (non-self) edges out of s: [(label, next, p, source)] sorted by label."""
        self._refresh()
        out = []
        for a in sorted(self.labels):
            pr = self.predict(s, a, use_inferred)
            if pr["next"] is not None and pr["next"] != s:
                out.append((a, pr["next"], pr["p"], pr["source"]))
        return out

    def untried(self, s: str, labels, use_inferred: bool = True):
        d = self.k.store.data["semantic"]
        inf = self.inferred() if use_inferred else {}
        return [a for a in sorted(labels) if f"T|{s}|{a}" not in d and (s, a) not in inf]

    def simulate_workspace_plan(self, state, plan, source_texts=None):
        """Predict owner workspace effects without touching the environment."""
        return simulate_workspace_plan(state, plan, source_texts)

    def simulate_mission(self, agent, mission, *, root_dir=None, auth_key=None):
        from xaip.planning.mission_planner import simulate_mission
        return simulate_mission(agent, mission, root_dir=root_dir, auth_key=auth_key)


def _workspace_path(value):
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise ValueError('bounded nonempty relative path required')
    if '\\' in value:
        raise ValueError('canonical forward-slash relative path required')
    devices = {'con', 'prn', 'aux', 'nul', 'conin$', 'conout$'}
    devices.update(prefix + number for prefix in ('com', 'lpt') for number in '123456789¹²³')
    for part in value.split('/'):
        if (not part or part in ('.', '..') or part.rstrip(' .') != part
                or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
                or part.split('.', 1)[0].casefold() in devices
                or part.casefold() in ('.git', '.brain-key')):
            raise ValueError('unsafe or protected relative path')
    return value


def _workspace_overlap(left, right):
    left, right = left.casefold(), right.casefold()
    return left == right or left.startswith(right + '/') or right.startswith(left + '/')


def _workspace_target(path, module, level, files, *, sibling_only=False):
    parent = path.split('/')[:-1]
    if level and (not parent or level > len(parent)):
        return None, 'relative'
    prefixes = [parent[:len(parent) - level + 1] if level else parent]
    if not level and not sibling_only and parent: prefixes.append([])
    for position, prefix in enumerate(prefixes):
        stem = '/'.join(prefix + module.split('.')) if module else '/'.join(prefix)
        scope = 'relative' if level else 'root' if position else 'sibling'
        for candidate in (stem + '.py', stem + '/__init__.py'):
            if candidate in files: return candidate, scope
        if stem and any(name.startswith(stem + '/') and name.casefold().endswith('.py') for name in files):
            return stem + '/', scope
    return None, 'relative' if level else 'sibling'


def _workspace_symbol(path, symbol, texts, files, seen=()):
    """Prove a static module binding, including local package re-exports."""
    identity = (path, symbol)
    if identity in seen or path not in texts: return False
    try: tree = ast.parse(texts[path].lstrip('\ufeff'))
    except (SyntaxError, ValueError, RecursionError): return False
    bound = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            bound = True
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(item, ast.Name) and item.id == symbol for target in targets for item in ast.walk(target)):
                bound = not isinstance(node, ast.AnnAssign) or node.value is not None
        elif isinstance(node, ast.Delete):
            if any(isinstance(item, ast.Name) and item.id == symbol for item in ast.walk(node)): bound = False
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                if name != symbol: continue
                if isinstance(node, ast.Import):
                    bound = True
                else:
                    target, _ = _workspace_target(path, node.module or '', node.level, files)
                    submodule, _ = _workspace_target(path, '.'.join(filter(None, [node.module, alias.name])), node.level, files)
                    bound = bool(submodule) or (not node.level and target is None) or bool(
                        target and _workspace_symbol(target, alias.name, texts, files, seen + (identity,)))
    return bound


def _workspace_imports(path, text, files, *, sibling_only=False, source_texts=None):
    """Resolve static local imports from supplied text and virtual paths only."""
    try:
        tree = ast.parse(text.lstrip('\ufeff'))
    except (SyntaxError, ValueError, RecursionError):
        return [], False
    references = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)): continue
        if isinstance(node, ast.Import):
            modules = [(alias.name, 0, False) for alias in node.names]
        elif node.module:
            modules = [(node.module, node.level, False)]
            modules += [(node.module + '.' + alias.name, node.level, True)
                        for alias in node.names if alias.name != '*']
        else:
            modules = [(alias.name, node.level, False) for alias in node.names if alias.name != '*']
        for module, level, member in modules:
            resolved, scope = _workspace_target(path, module, level, files, sibling_only=sibling_only)
            local_member = False
            if member and not resolved:
                base, symbol = module.rsplit('.', 1)
                owner, scope = _workspace_target(path, base, level, files, sibling_only=sibling_only)
                local_member = owner is not None
                if owner and _workspace_symbol(owner, symbol, source_texts or {}, files): resolved = owner
            references.append({'source': path, 'module': '.' * level + module,
                               'line': node.lineno, 'target': resolved, 'scope': scope,
                               'relative': bool(level), 'member': member, 'local_member': local_member})
    return references, True


def simulate_workspace_plan(state, plan, source_texts=None, *, permitted_generated_quarantines=()):
    """Apply a bounded sequence to a virtual workspace and check hard constraints.

    Observations and source text are inputs; this function performs no filesystem
    reads, writes, inference calls or mutations of the caller's objects. Existing
    unresolved external imports are not evidence of newly broken local imports.
    """
    from xaip.python_tools import simulate_workspace_plan_hash
    state = state.to_dict() if hasattr(state, 'to_dict') else copy.deepcopy(state)
    plan = plan.to_dict() if hasattr(plan, 'to_dict') else copy.deepcopy(plan)
    if isinstance(plan, list): plan = {'actions': plan}
    if not isinstance(state, dict) or not isinstance(plan, dict):
        raise ValueError('workspace state and task plan must be mappings')
    files = copy.deepcopy(state.get('files', {})); directories = set(state.get('directories', []))
    if not isinstance(files, dict) or len(files) > 10000 or len(directories) > 10000:
        raise ValueError('workspace prediction exceeds its bounded working set')
    constraints = plan.get('constraints', {})
    if not isinstance(constraints, dict): raise ValueError('task constraints must be a mapping')
    actions = plan.get('actions', [])
    if not isinstance(actions, list) or len(actions) > 10000:
        raise ValueError('task actions must be a bounded list')
    excluded = list(dict.fromkeys(constraints.get('exclude', []) + constraints.get('preserve_paths', [])
                    + state.get('read_exclusions', {}).get('paths', [])
                    + state.get('read_exclusions', {}).get('withheld_files', [])))
    violations = []; moved = []; created = []; quarantined = []
    def violation(kind, **detail):
        violations.append(dict(kind=kind, **detail))
    def path(value):
        try: return _workspace_path(value)
        except ValueError as error:
            violation('path_traversal', path=value, reason=str(error)); return None
    for name in list(files) + list(directories):
        # Git is an observed preserved directory, never an eligible mutation.
        if name.split('/')[-1].casefold() == '.git': continue
        path(name)
    checked_excluded = []
    for name in excluded:
        normalized = path(name)
        if normalized: checked_excluded.append(normalized)
    excluded = checked_excluded
    aliases = {}
    for name in list(files) + sorted(directories):
        if name.casefold() in aliases:
            violation('path_collision', path=name, other=aliases[name.casefold()])
        aliases[name.casefold()] = name
    before = plan.get('before')
    if (plan.get('root', state.get('root', '')) != state.get('root', '')
            or plan.get('root_identity', state.get('root_identity', {})) != state.get('root_identity', {})):
        violation('stale_observation', reason='plan workspace identity differs from checked observation')
    if before is not None:
        expected = {p: (m.get('sha256'), m.get('size')) for p, m in before.get('files', {}).items()}
        actual = {p: (m.get('sha256'), m.get('size')) for p, m in files.items()}
        if (expected != actual or set(before.get('directories', [])) != directories
                or before.get('root_identity', {}) != state.get('root_identity', {})):
            violation('stale_observation', reason='plan snapshot differs from checked observation')
    texts = copy.deepcopy(source_texts or {})
    if (not isinstance(texts, dict) or len(texts) > 256
            or any(not isinstance(text, str) for text in texts.values())
            or sum(len(text.encode('utf-8')) for text in texts.values()) > 16 * 1024 ** 2):
        raise ValueError('source texts exceed bounded Python observation')
    unread = (state.get('read_exclusions', {}).get('paths', [])
              + state.get('read_exclusions', {}).get('withheld_files', []))
    for name, text in list(texts.items()):
        if name not in files or files[name].get('sha256') is None or any(_workspace_overlap(name, item) for item in unread):
            violation('exclusion_violation' if name in files else 'stale_source', source=name)
            texts.pop(name); continue
        meta = files[name]; digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if meta.get('sha256') is not None and digest != meta['sha256']:
            violation('stale_hash', source=name, expected=meta['sha256'], observed=digest)
    baseline = {}
    for name, text in texts.items():
        refs, _ = _workspace_imports(name, text, files, source_texts=texts)
        baseline[name] = refs
    origins = {name: name for name in files}
    initial_bytes = sum(meta.get('size', 0) for meta in files.values())
    expanded = [dict(kind='mkdir', destination=name) for name in plan.get('created_directories', [])]
    for action in actions:
        if not isinstance(action, dict):
            violation('invalid_action', reason='task action must be a mapping'); continue
        if action.get('enabled') is False: continue
        if action.get('kind') == 'organize':
            expanded += [dict(kind='copy' if constraints.get('keep_originals') or source in constraints.get('copy_paths', []) else 'move', source=source, destination=destination)
                         for source, destination in action.get('moves', {}).items()]
            if action.get('quarantine'):
                expanded += [dict(kind='quarantine', source=source) for source in action.get('paths', [])]
        elif action.get('kind') in ('inspect', 'query', 'ingest', 'analyze_tables'):
            continue
        elif action.get('kind') in ('repair', 'report'):
            # A native proposal is not a known effect until verification supplies
            # concrete replacement/output text in a final file plan.
            violation('unknown_content', action=action['kind'],
                      reason='simulate the final verified replacement/output file actions')
        else: expanded.append(action)
    def exclusion(source, destination):
        overlaps = [item for item in excluded for name in (source, destination)
                    if name and _workspace_overlap(name, item)]
        if overlaps:
            violation('exclusion_violation', source=source, destination=destination,
                      exclusions=sorted(set(overlaps))); return True
        return False
    def destination_free(name, *, directory=False, replacing=None):
        occupied = set(files) | directories
        for other in sorted(occupied):
            if other == replacing: continue
            if name.casefold() == other.casefold():
                if directory and name == other and other in directories: continue
                violation('path_collision', destination=name, other=other); return False
            if other in files and name.casefold().startswith(other.casefold() + '/'):
                violation('path_collision', destination=name, other=other); return False
            if other.casefold().startswith(name.casefold() + '/'):
                if not directory:
                    violation('path_collision', destination=name, other=other); return False
            parts = name.split('/')
            for index in range(1, len(parts)):
                ancestor = '/'.join(parts[:index])
                if ancestor.casefold() == other.casefold() and ancestor != other:
                    violation('path_collision', destination=name, other=other, reason='directory case alias'); return False
        return True
    def parents(name):
        parts = name.split('/')
        directories.update('/'.join(parts[:index]) for index in range(1, len(parts)))
    protected_projects = state.get('project_roots', [])
    references = set(state.get('referenced_files', []))
    # An internal caller may supply this one scope only after the environment
    # has verified a signed generated-report plan. Ordinary previews retain the
    # existing reference policy; this parameter grants no execution authority.
    permitted_quarantines=set(permitted_generated_quarantines)
    if permitted_quarantines:
        authorization=plan.get('report_quarantine_authorization')
        if (len(permitted_quarantines)!=1 or not isinstance(authorization,dict)
                or authorization.get('schema')!='projectx-generated-report-quarantine-v1'
                or permitted_quarantines!={authorization.get('output')}
                or len(expanded)!=1 or expanded[0].get('kind')!='quarantine'
                or expanded[0].get('source') not in permitted_quarantines
                or expanded[0].get('source_identity')!=state.get('files',{}).get(expanded[0].get('source'),{}).get('identity')):
            raise ValueError('invalid verified generated-report simulation scope')
    audit = set(state.get('audit_files', []))
    # Whole-project relocation is a hypothetical typed-plan operation. The
    # filesystem executor still decides which of these previews it can execute.
    relocations = set()
    moves = {a.get('source'): a.get('destination') for a in expanded if a.get('kind') == 'move'}
    for project in protected_projects:
        if project == '.': continue
        members = [name for name in files if name.startswith(project + '/')]
        roots = set()
        for name in members:
            destination = moves.get(name)
            suffix = name[len(project):]
            if not isinstance(destination, str) or not destination.endswith(suffix): break
            roots.add(destination[:-len(suffix)])
        else:
            if members and len(roots) == 1 and next(iter(roots)): relocations.update(members)
    def protected(name):
        return name and any(project == '.' or name == project or name.startswith(project + '/')
                            for project in protected_projects)
    for action in expanded:
        kind = action.get('kind')
        if kind not in ('move', 'copy', 'generate', 'replace', 'quarantine', 'mkdir'):
            violation('unsupported_action', action=kind); continue
        source = path(action.get('source')) if kind in ('move', 'copy', 'replace', 'quarantine') else None
        destination = path(action.get('destination', source)) if kind != 'quarantine' else None
        if (kind in ('move', 'copy', 'replace', 'quarantine') and not source
                or kind != 'quarantine' and not destination): continue
        if exclusion(source, destination): continue
        if (any(name and any(_workspace_overlap(name, item) for item in audit) for name in (source, destination))
                or kind in ('move', 'copy', 'quarantine') and (source in references and source not in relocations
                    and not (kind=='quarantine' and source in permitted_quarantines)
                    or protected(source) and source not in relocations)
                or kind in ('move', 'copy') and protected(destination) and source not in relocations):
            violation('protection_violation', source=source, destination=destination,
                      reason='authenticated audit, referenced file or preserved project role'); continue
        if source:
            if source not in files:
                violation('missing_source', source=source); continue
            meta = files[source]
            expected = action.get('sha256', action.get('source_sha256', action.get('expected_sha256')))
            if expected is not None and expected != meta.get('sha256'):
                violation('stale_hash', source=source, expected=expected, observed=meta.get('sha256')); continue
            if action.get('size', meta.get('size')) != meta.get('size'):
                violation('stale_hash', source=source, reason='source byte size changed'); continue
        if kind in ('move', 'copy') and source == destination: continue
        if kind == 'replace' and destination != source:
            violation('invalid_action', source=source, destination=destination, reason='replace must retain its path'); continue
        if destination and not destination_free(destination, directory=kind == 'mkdir', replacing=source if kind == 'replace' else None):
            continue
        if kind == 'move':
            files[destination] = files.pop(source); origins[destination] = origins.pop(source)
            if source in texts: texts[destination] = texts.pop(source)
            parents(destination); moved.append({'source': source, 'destination': destination})
        elif kind == 'copy':
            files[destination] = dict(files[source]); files[destination].pop('identity', None)
            origins[destination] = origins[source]
            if source in texts: texts[destination] = texts[source]
            parents(destination); created.append(destination)
        elif kind == 'quarantine':
            files.pop(source); origins.pop(source, None); texts.pop(source, None); quarantined.append(source)
        elif kind == 'mkdir':
            parents(destination); directories.add(destination)
        else:
            text = action.get('text', action.get('content'))
            digest, size = action.get('after_sha256'), action.get('after_size')
            if isinstance(text, str):
                data = text.encode('utf-8'); calculated = hashlib.sha256(data).hexdigest()
                if digest is not None and digest != calculated or size is not None and size != len(data):
                    violation('stale_hash', destination=destination, reason='replacement bytes differ from plan'); continue
                digest, size = calculated, len(data)
            if not isinstance(digest, str) or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest) or type(size) is not int or size < 0:
                violation('unknown_content', destination=destination); continue
            meta = dict(files.get(source, {})); meta.update(sha256=digest, size=size)
            meta.pop('identity', None); files[destination] = meta
            origins.setdefault(destination, None); parents(destination)
            if destination.casefold().endswith('.py'):
                if isinstance(text, str): texts[destination] = text
                else: texts.pop(destination, None)
            if kind == 'generate': created.append(destination)
    valid = []; broken = []; dependencies = {}
    mutations = bool(expanded)
    missing_texts = [name for name in files if name.casefold().endswith('.py') and name not in texts]
    if mutations and missing_texts:
        violation('incomplete_import_observation', paths=sorted(missing_texts),
                  reason='bounded checked source text is required to verify Python imports')
    local_names = {name.rsplit('/', 1)[-1][:-3] for name in state.get('files', {}) if name.casefold().endswith('.py')}
    for name, text in sorted(texts.items()):
        refs, parsed = _workspace_imports(name, text, files, source_texts=texts)
        origin = origins.get(name)
        old_refs = baseline.get(origin, [])
        prior = {ref['module']: ref for ref in old_refs if ref['target']}
        if not parsed:
            # Existing syntax damage can be repaired, but a newly introduced
            # syntax error is a failed code prediction.
            if origin is None or origin in baseline and _workspace_imports(origin, (source_texts or {}).get(origin, ''), state.get('files', {}))[1]:
                violation('invalid_python', source=name)
            continue
        dependencies[name] = {'independent': not refs, 'local': []}
        sibling_by_key = {}
        if any(ref['scope'] == 'sibling' for ref in prior.values()):
            sibling_refs, _ = _workspace_imports(name, text, files, sibling_only=True, source_texts=texts)
            sibling_by_key = {(ref['module'], ref['line']): ref for ref in sibling_refs}
        old_modules = {ref['module'] for ref in old_refs}
        for ref in refs:
            previous = prior.get(ref['module'])
            if previous and previous['scope'] == 'sibling':
                ref = sibling_by_key.get((ref['module'], ref['line']), ref)
            if ref['target']:
                valid.append(ref); dependencies[name]['local'].append(ref['target'])
            elif previous or (ref.get('local_member') and ref['module'] not in old_modules) or (not ref['member'] and ref['module'] not in old_modules
                              and (ref['relative'] or ref['module'].split('.')[0] in local_names)):
                item = dict(ref, previous_target=previous['target'] if previous else None)
                broken.append(item); violation('broken_import', **item)
        dependencies[name]['local'] = sorted(set(dependencies[name]['local']))
    markers = {'pyproject.toml', 'setup.py', 'setup.cfg', 'package.json', 'cargo.toml', '__init__.py'}
    projects = {name.rsplit('/', 1)[0] if '/' in name else '.' for name in files
                if name.rsplit('/', 1)[-1].casefold() in markers}
    for name, dependency in dependencies.items():
        parent = name.rsplit('/', 1)[0] if '/' in name else '.'
        if dependency['local'] and parent != '.' and not any(
                parent == item or parent.startswith(item + '/') or item == '.' for item in projects):
            projects.add(parent)
    if not mutations: projects = set(state.get('project_roots', []))
    schemas = {name: copy.deepcopy(state['table_schemas'][origin]) for name, origin in origins.items()
               if origin in state.get('table_schemas', {})}
    predicted = {'schema': 'projectx-workspace-v1', 'root': state.get('root', ''),
                 'root_identity': copy.deepcopy(state.get('root_identity', {})),
                 'files': {name: meta for name, meta in sorted(files.items()) if name not in state.get('audit_files', [])},
                 'directories': sorted(directories),
                 'project_roots': sorted(projects), 'table_schemas': schemas,
                 'code_dependencies': dependencies, 'excluded_paths': excluded,
                 'audit_files': copy.deepcopy(state.get('audit_files', []))}
    uncertain = {'incomplete_import_observation', 'unknown_content', 'unsupported_action'}
    safe = not violations
    status = 'safe' if safe else 'clarification_required' if all(item['kind'] in uncertain for item in violations) else 'blocked'
    result = {'schema': 'projectx-counterfactual-v1', 'safe': safe, 'status': status,
              'violations': violations, 'predicted_state': predicted, 'moved_paths': moved,
              'created_paths': created, 'quarantined_paths': quarantined,
              'preserved_exclusions': excluded, 'valid_imports': valid, 'broken_imports': broken,
              'estimated_byte_delta': sum(meta.get('size', 0) for meta in files.values()) - initial_bytes,
              'risk_score': min(1.0, len(violations) * 0.25 + len(expanded) / 1000)}
    result['prediction_hash'] = simulate_workspace_plan_hash(result)
    return result
