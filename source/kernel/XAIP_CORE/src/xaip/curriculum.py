"""Bounded deterministic practice from audited syntax and counterexample lessons.

Generated answers and candidate observations run only in the existing interpreter.
The generator never writes; promotion follows complete training and heldout checks.
"""
from __future__ import annotations

import ast
import copy
import math
import re
from itertools import islice

from xaip.kernel.kernel import _check_json, canon, sha
from xaip.python_tools import (extract_ast_concepts, known_concepts, resolve_tool,
                               synthesize_python_tool, valid_concept_record,
                               valid_mistake_record, promote_curriculum_tool,
                               curriculum_call, curriculum_tests, values_equal, known_tools)

MAX_CONCEPTS = 32
MAX_CONCEPT_NODES = 256
MAX_PAIR_SEARCH = 256


def _budget(value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("max_exercises must be int")
    value = int.__int__(value)
    if not 1 <= value <= 16:
        raise ValueError("max_exercises must be between 1 and 16")
    return value


def _expression(template):
    # Parse already authenticated, canonical pure syntax; execution remains sandboxed.
    return ast.parse(template, mode="eval").body


def _source(name, arity, template):
    return f"def {name}({', '.join('p' + str(i) for i in range(arity))}):\n    return {template}\n"


def _canonical(arity, expression):
    concepts = extract_ast_concepts(_source("practice", arity, ast.unparse(expression)))
    if len(concepts) != 1 or concepts[0]["arity"] != arity:
        raise ValueError("practice requires one canonical pure expression")
    return concepts[0]


def _uses_all(concept):
    expression = _expression(concept["template"])
    used = {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}
    return ({"p" + str(i) for i in range(concept["arity"])} <= used
            and concept["template"] != "p0"
            and len(list(ast.walk(expression))) <= MAX_CONCEPT_NODES)


def _sequence_slots(expression):
    slots = set()
    for node in ast.walk(expression):
        value = None
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            value = node.value
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"len", "sum", "min", "max", "sorted", "reversed"}
              and len(node.args) == 1):
            value = node.args[0]
        elif isinstance(node, ast.comprehension):
            value = node.iter
        if isinstance(value, ast.Name) and value.id in {"p0", "p1"}:
            slots.add(int(value.id[1:]))
    return slots


def _inputs(arity, expression):
    """Small compatible numeric/sequence domains, including disjoint edge inputs."""
    slots = _sequence_slots(expression)
    if arity == 1 and not slots:
        return ([[value] for value in (-3.75, -1.25, 0, 2.125, 5.5)],
                [[value] for value in (-11.375, -.333, 1.875, 9.25, 17)])
    if arity == 1 and slots == {0}:
        return ([[value] for value in ([2, 5], [-4, 1, 6], [0], [7, -2], [3, 8, 1])],
                [[value] for value in ([], [13, 2, 4], [-7, -3], [0, 5], [9])])
    if arity == 2 and not slots:
        return ([[5, 2], [9, 4], [-3, 2], [4, -3], [2, 0]],
                [[11, 3], [-8, 5], [0, -2], [7, 0], [-6, -4]])
    if arity == 2 and len(slots) == 1:
        pairs = ([[[2, 5], 0], [[4, -2], 1], [[1, 7, 3], 2], [[0, 6], -1], [[2], 2]],
                 [[[9, 12, 4], 1], [[], 0], [[3, -9], -2], [[7], 4], [[5, 8], 0]])
        if slots == {1}:
            pairs = tuple([[row[1], row[0]] for row in group] for group in pairs)
        return pairs
    return ([], [])


class _Harden(ast.NodeTransformer):
    def __init__(self):
        self.guards = []

    def _wrap(self, node, condition):
        self.guards.append(ast.unparse(condition))
        return ast.IfExp(test=condition, body=ast.Constant(value=0), orelse=node)

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            return self._wrap(node, ast.Compare(left=copy.deepcopy(node.right),
                ops=[ast.Eq()], comparators=[ast.Constant(value=0)]))
        if (isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant)
                and type(node.right.value) is float and math.isfinite(node.right.value)
                and node.right.value > 0 and not node.right.value.is_integer()):
            return self._wrap(node, ast.Compare(left=copy.deepcopy(node.left),
                ops=[ast.Lt()], comparators=[ast.Constant(value=0)]))
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.value, ast.Name) and node.value.id in {"p0", "p1"}
                and (isinstance(node.slice, ast.Name) or isinstance(node.slice, ast.Constant)
                     and type(node.slice.value) is int)):
            index = copy.deepcopy(node.slice)
            condition = ast.BoolOp(op=ast.Or(), values=[
                ast.Compare(left=copy.deepcopy(index), ops=[ast.Lt()], comparators=[ast.Constant(value=0)]),
                ast.Compare(left=index, ops=[ast.GtE()], comparators=[ast.Call(
                    func=ast.Name(id="len", ctx=ast.Load()), args=[copy.deepcopy(node.value)], keywords=[])])])
            return self._wrap(node, condition)
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Name) and node.func.id in {"min", "max"}
                and len(node.args) == 1 and not node.keywords
                and isinstance(node.args[0], ast.Name) and node.args[0].id in {"p0", "p1"}):
            return self._wrap(node, ast.Compare(left=ast.Call(
                func=ast.Name(id="len", ctx=ast.Load()), args=[copy.deepcopy(node.args[0])], keywords=[]),
                ops=[ast.Eq()], comparators=[ast.Constant(value=0)]))
        return node


class _Compose(ast.NodeTransformer):
    def __init__(self, inner):
        self.inner = inner

    def visit_Name(self, node):
        return copy.deepcopy(self.inner) if node.id == "p0" else node


def _cases(source, name, inputs):
    result = []
    for args in inputs:
        try:
            expected = curriculum_call(source, name, args)
            _check_json(expected)
            result.append({"args": copy.deepcopy(args), "expected": copy.deepcopy(expected)})
        except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
            continue
    return result


def _influential(source, name, cases, arity):
    """Require an observable effect for each parameter with all others fixed."""
    if len(cases) < 3:
        return False
    for index in range(arity):
        changed = False
        for baseline in cases[:4]:
            for alternate in cases[:5]:
                args = copy.deepcopy(baseline["args"])
                args[index] = copy.deepcopy(alternate["args"][index])
                try:
                    actual = curriculum_call(source, name, args)
                    if not values_equal(actual, baseline["expected"]):
                        changed = True
                        break
                except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
                    continue
            if changed:
                break
        if not changed:
            return False
    return True


class CurriculumGenerator:
    """Read-only exercise generator; at most 32 concepts and 256 ordered pairs."""
    def __init__(self, agent):
        self.agent = agent

    def _records(self):
        records = []
        for key in islice(self.agent.k.store.keys("semantic", "CONCEPT|"), 512):
            record = self.agent.k.store.get("semantic", key)
            if not valid_concept_record(record) or record["id"] != key:
                continue
            concept = record["content"]
            if concept.get('kind') == 'imperative_loop':
                # Composition and guard hardening currently operate on expressions;
                # imperative concepts remain available to workspace/tool synthesis.
                continue
            if (concept["arity"] in (1, 2) and concept["uses"] < 2**63 - 1
                    and _uses_all(concept)):
                source = _source("practice", concept["arity"], concept["template"])
                groups = _inputs(concept["arity"], _expression(concept["template"]))
                cases = _cases(source, "practice", groups[0] + groups[1])
                if (not _influential(source, "practice", cases, concept["arity"])
                        or concept["arity"] == 1 and all(
                            values_equal(case["expected"], case["args"][0]) for case in cases)):
                    continue
                records.append(record)
                if len(records) == MAX_CONCEPTS:
                    break
        return records

    def _mistakes(self):
        records = []
        for key in islice(self.agent.k.store.keys("semantic", "MISTAKE|"), 512):
            record = self.agent.k.store.get("semantic", key)
            if valid_mistake_record(record) and record["id"] == key:
                records.append(record)
        return records

    def _exercise(self, kind, records, expression, original=None, guards=None):
        # Earlier yielded practices may already have consumed a parent's final
        # bounded use counter. Recheck live records before planning another one.
        for record in records:
            live = self.agent.k.store.get("semantic", record["id"])
            if (not valid_concept_record(live) or live["id"] != record["id"]
                    or live["content"]["uses"] >= 2**63 - 1):
                return None
        arity = records[0]["content"]["arity"]
        concept = _canonical(arity, expression)
        if kind == "compose" and self.agent.k.store.get(
                "semantic", "CONCEPT|" + sha(canon(concept))[:16]) is not None:
            return None
        identity = {"kind": kind, "concept": concept, "inputs": [record["id"] for record in records]}
        name = "auto_" + sha(canon(identity))[:8]
        if resolve_tool(self.agent, name) is not None:
            return None
        source = _source(name, arity, concept["template"])
        train_inputs, heldout_inputs = _inputs(arity, _expression(records[0]["content"]["template"]))
        original_source = _source(name, arity, original or records[0]["content"]["template"])
        parent_ids = {record["id"] for record in records}
        names = {tool["content"]["name"] for tool in islice(known_tools(self.agent), 32)
                 if parent_ids & set(tool["provenance"])}
        # A lesson contributes only after its exact input reproduces the recorded
        # failure and the guarded reference repairs it. Canonical probes still
        # cover concepts that have never been attached to an invented tool.
        reference_ids = set()
        if kind == "harden":
            for record in self._mistakes():
                if len(reference_ids) >= 16:
                    break
                lesson = record["content"]
                if (lesson["tool_or_func"] not in names
                        and not parent_ids & set(record["provenance"])):
                    continue
                args = lesson["counterexample_args"]
                if len(args) != arity:
                    continue
                try:
                    expected = curriculum_call(source, name, args)
                    try:
                        actual = curriculum_call(original_source, name, args)
                        failure = "value_mismatch" if not values_equal(actual, expected) else None
                    except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError) as exc:
                        failure = type(exc.__cause__ or exc).__name__
                    if failure != lesson["failure_kind"]:
                        continue
                except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
                    continue
                if args not in train_inputs and args not in heldout_inputs:
                    if len(train_inputs) >= 8:
                        continue
                    train_inputs.append(copy.deepcopy(args))
                reference_ids.add(record["id"])
        training, heldout = _cases(source, name, train_inputs), _cases(source, name, heldout_inputs)
        if len(training) < 3 or len(heldout) < 3:
            return None
        lessons = []
        for case in training + heldout:
            try:
                actual = curriculum_call(original_source, name, case["args"])
                if values_equal(actual, case["expected"]):
                    continue
                failure_kind = "value_mismatch"
            except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError) as exc:
                failure_kind = type(exc.__cause__ or exc).__name__
            if kind == "harden":
                lessons.append({"failure_kind": failure_kind, "counterexample_args": copy.deepcopy(case["args"]),
                    "guard_applied": " or ".join(guards or []), "resolved": True})
        if kind == "harden" and not lessons:
            return None
        if kind == "compose":
            # Each constituent must visibly affect this compatible domain.
            inner = _cases(original_source, name, [case["args"] for case in training + heldout])
            if len(inner) != len(training) + len(heldout):
                return None
            if all(values_equal(a["expected"], b["expected"])
                   for a, b in zip(inner, training + heldout)):
                return None
            if any(all(values_equal(case["expected"], case["args"][index])
                       for case in training + heldout) for index in range(arity)):
                return None
            outer = records[1]["content"]
            outer_source = _source(name, 1, outer["template"])
            outer_cases = _cases(outer_source, name, [[case["expected"]] for case in inner])
            if len(outer_cases) != len(inner):
                return None
            if all(values_equal(case["expected"], value["expected"])
                   for case, value in zip(outer_cases, inner)):
                return None
            if not _influential(source, name, training + heldout, arity):
                return None
        return {"kind": kind, "name": name, "source": source, "reference_source": source,
                "params": ["p" + str(i) for i in range(arity)], "training": training,
                "heldout": heldout, "concept_ids": sorted({record["id"] for record in records}),
                "mistake_ids": sorted(reference_ids), "lessons": lessons[:16], "concept": concept}

    def generate(self, max_exercises=4):
        limit = _budget(max_exercises)
        self.agent.k.store.verify_integrity()
        records, emitted, seen = self._records(), 0, set()
        for record in records:
            try:
                hardener = _Harden()
                expression = hardener.visit(_expression(record["content"]["template"]))
                if not hardener.guards or len(hardener.guards) > 4:
                    continue
                exercise = self._exercise("harden", [record], expression,
                    original=record["content"]["template"], guards=hardener.guards)
            except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
                continue
            if exercise is not None and exercise["name"] not in seen:
                seen.add(exercise["name"])
                yield copy.deepcopy(exercise)
                emitted += 1
                if emitted == limit:
                    return
        pairs = ((inner, outer) for inner in records for outer in records
                 if inner["id"] != outer["id"] and outer["content"]["arity"] == 1)
        for inner, outer in islice(pairs, MAX_PAIR_SEARCH):
            try:
                expression = _Compose(_expression(inner["content"]["template"])).visit(
                    _expression(outer["content"]["template"]))
                exercise = self._exercise("compose", [inner, outer], expression)
            except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
                continue
            if exercise is not None and exercise["name"] not in seen:
                seen.add(exercise["name"])
                yield copy.deepcopy(exercise)
                emitted += 1
                if emitted == limit:
                    return


def run_curriculum(agent, max_exercises=4):
    """Verify at most max_exercises practices and promote only full heldout passes."""
    limit = _budget(max_exercises)
    agent.k.store.verify_integrity()
    receipt = {"exercises_attempted": 0, "exercises_solved": 0, "tools_invented": [],
               "concepts_composed": [], "concept_ids": [], "mistake_ids": [],
               "evidence": [], "tick": agent.k.meta["tick"]}
    for exercise in CurriculumGenerator(agent).generate(limit):
        receipt["exercises_attempted"] += 1
        try:
            result = synthesize_python_tool(exercise["name"], exercise["training"],
                exercise["params"], 1, exercise["source"])
            if not curriculum_tests(result["source"], exercise["name"], exercise["heldout"]):
                continue
        except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
            continue
        receipt["exercises_solved"] += 1
        if not agent.k.config["learning_enabled"]:
            continue
        promoted = promote_curriculum_tool(agent, result, exercise)
        receipt["tools_invented"].append(promoted["tool_id"])
        if exercise["kind"] == "compose":
            receipt["concepts_composed"].append(promoted["concept_id"])
        receipt["concept_ids"].extend(exercise["concept_ids"] + [promoted["concept_id"]])
        receipt["mistake_ids"].extend(promoted["mistake_ids"])
        receipt["evidence"].extend(promoted["evidence"])
    for field in ("tools_invented", "concepts_composed", "concept_ids", "mistake_ids", "evidence"):
        receipt[field] = sorted(set(receipt[field]))
    return copy.deepcopy(receipt)


def valid_curriculum_receipt(receipt):
    """Require exact finite typed counters and explicit bound provenance lists."""
    fields = {"exercises_attempted", "exercises_solved", "tools_invented", "concepts_composed",
              "concept_ids", "mistake_ids", "evidence", "tick"}
    if (not isinstance(receipt, dict) or set(receipt) != fields
            or any(type(receipt[field]) is not int for field in
                   ("exercises_attempted", "exercises_solved", "tick"))
            or not 0 <= receipt["exercises_solved"] <= receipt["exercises_attempted"] <= 16
            or not 0 <= receipt["tick"] <= 2**63 - 1):
        return False
    for field in fields - {"exercises_attempted", "exercises_solved", "tick"}:
        values = receipt[field]
        if (not isinstance(values, list) or len(values) > 1024
                or any(not isinstance(value, str) or not value for value in values)
                or values != sorted(set(values))):
            return False
    for field, pattern in (("tools_invented", r"TOOL\|auto_[0-9a-f]{8}"),
                           ("concepts_composed", r"CONCEPT\|[0-9a-f]{16}"),
                           ("concept_ids", r"CONCEPT\|[0-9a-f]{16}"),
                           ("mistake_ids", r"MISTAKE\|[0-9a-f]{16}")):
        if any(re.fullmatch(pattern, key) is None for key in receipt[field]):
            return False
    if any(re.fullmatch(r"(?:TOOL\|auto_[0-9a-f]{8}|CONCEPT\|[0-9a-f]{16}|MISTAKE\|[0-9a-f]{16}|E:[1-9][0-9]*)",
                        key) is None for key in receipt["evidence"]):
        return False
    if (len(receipt["tools_invented"]) != receipt["exercises_solved"]
            or len(receipt["concepts_composed"]) > receipt["exercises_solved"]
            or not set(receipt["concepts_composed"]) <= set(receipt["concept_ids"])
            or not set(receipt["tools_invented"] + receipt["concept_ids"] + receipt["mistake_ids"])
                   <= set(receipt["evidence"])
            or receipt["exercises_solved"] > 0 and not receipt["concept_ids"]):
        return False
    return True


def valid_curriculum_references(agent, receipt):
    """Every cited practice, tool, concept and lesson must still be live."""
    if not valid_curriculum_receipt(receipt):
        return False
    for key in receipt["concept_ids"]:
        record = agent.k.store.get("semantic", key)
        if not valid_concept_record(record) or record["id"] != key:
            return False
    for key in receipt["mistake_ids"]:
        record = agent.k.store.get("semantic", key)
        if not valid_mistake_record(record) or record["id"] != key:
            return False
    allowed = set(receipt["concept_ids"] + receipt["mistake_ids"] + receipt["tools_invented"])
    bound_evidence, composed, event_tools = set(receipt["tools_invented"]), set(), set()
    for key in receipt["tools_invented"]:
        record = resolve_tool(agent, key.removeprefix("TOOL|"))
        if (record is None or record["id"] != key or record["source"] != "self_train"
                or not set(record["provenance"]) & set(receipt["concept_ids"])):
            return False
        if not curriculum_tests(record["content"]["source"], record["content"]["name"],
                                record["content"]["examples"]):
            return False
        concepts = extract_ast_concepts(record["content"]["source"])
        if len(concepts) != 1:
            return False
        concept_id = "CONCEPT|" + sha(canon(concepts[0]))[:16]
        if concept_id not in receipt["concept_ids"] or concept_id not in record["provenance"]:
            return False
        bound_evidence.update(set(record["provenance"]) & set(receipt["evidence"]))
    for key in receipt["evidence"]:
        if key in allowed:
            continue
        record = agent.k.store.get("episodic", key)
        if (not isinstance(record, dict) or record.get("id") != key
                or record.get("type") != "curriculum_exercise" or record.get("source") != "self_train"
                or not isinstance(record.get("relations"), dict) or not agent.mem.valid(record)
                or not isinstance(record.get("content"), dict)
                or record["content"].get("tool") not in receipt["tools_invented"]
                or record["content"].get("concept") not in receipt["concept_ids"]
                or not isinstance(record.get("provenance"), list)
                or any(not isinstance(item, str) or not item for item in record["provenance"])
                or any(type(record.get(field)) is not int or not minimum <= record[field] <= 2**63 - 1
                       for field, minimum in (("version", 1), ("n_evidence", 1)))
                or record["n_evidence"] < len(record["provenance"])
                or any(type(record.get(field)) not in (int, float) or not 0 <= record[field] <= 1
                       or not math.isfinite(record[field]) for field in ("confidence", "reliability"))
                or not set(record["provenance"]) <= set(receipt["concept_ids"])):
            return False
        content = record["content"]
        if (set(content) != {"kind", "tool", "concept", "training_verified", "heldout_verified",
                            "source_sha256", "examples_sha256"}
                or content["kind"] not in {"harden", "compose"}
                or any(type(content[field]) is not int or not 3 <= content[field] <= 8
                       for field in ("training_verified", "heldout_verified"))
                or type(record.get("timestamp")) is not int or record["timestamp"] != receipt["tick"]
                or not record["provenance"] or len(record["provenance"]) > 2):
            return False
        if any(not isinstance(content[field], str) or re.fullmatch(r"[0-9a-f]{64}", content[field]) is None
               for field in ("source_sha256", "examples_sha256")):
            return False
        tool = resolve_tool(agent, content["tool"].removeprefix("TOOL|"))
        if (tool is None or key not in tool["provenance"]
                or content["training_verified"] + content["heldout_verified"] != len(tool["content"]["examples"])
                or tool["content"]["examples_verified"] != len(tool["content"]["examples"])
                or not set(record["provenance"]) <= set(tool["provenance"])
                or content["source_sha256"] != sha(tool["content"]["source"])
                or content["examples_sha256"] != sha(canon(tool["content"]["examples"]))
                or content["tool"] in event_tools):
            return False
        event_tools.add(content["tool"])
        examples = tool["content"]["examples"]
        boundary = content["training_verified"]
        training_inputs = [canon(case.get("args", [])) for case in examples[:boundary]]
        heldout_inputs = [canon(case.get("args", [])) for case in examples[boundary:]]
        if (len(training_inputs) != len(set(training_inputs))
                or len(heldout_inputs) != len(set(heldout_inputs))
                or set(training_inputs) & set(heldout_inputs)):
            return False
        if content["kind"] == "compose":
            concept = agent.k.store.get("semantic", content["concept"])
            if (concept["source"] != "self_train" or concept["content"]["origin"] != "self_train"
                    or concept["content"]["source_sha256"] != content["source_sha256"]
                    or key not in concept["provenance"]):
                return False
            composed.add(content["concept"])
    return (bound_evidence == set(receipt["evidence"])
            and composed == set(receipt["concepts_composed"])
            and event_tools == set(receipt["tools_invented"]))
