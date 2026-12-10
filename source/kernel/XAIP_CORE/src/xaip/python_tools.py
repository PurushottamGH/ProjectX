"""Pure tool synthesis and shared validation for audited cognitive consumers."""
import math
import re
import copy
import weakref

from xaip.environment.python_sandbox import (synthesize_python_tool, python_tool_definition,
                                             validate_function_tests, _tool_examples, extract_ast_concepts,
                                             py_call_function, py_function_tests, values_equal,
                                             infer_concept_type_sig, concept_function_source, safe_python_ast, _Budget, SynthesisError)
from xaip.kernel.kernel import _check_json, canon, sha
from xaip.cognition.keywords import valid_keywords, validate_intent
from xaip.environment.preconditions import (concept_preconditions, check_preconditions,
    concept_postconditions, validate_postconditions, check_postconditions, merge_postconditions, tool_postconditions)
from xaip.environment.relational_sandbox import (RelationalSandbox, RelationalBudgetExceeded, _path as relational_source_path,
    _tokens as relational_select_tokens, _scalar as relational_scalar)
from xaip.environment.schema_learning import induce_schemas, known_schemas, normalize_schema_support
from xaip.environment.learning_synthesis import synthesize as controlled_synthesize, inquire_programs, HardBudget
from xaip.environment.learning_synthesis import derive_input_domain
from xaip.environment.python_sandbox import _observation_key
from xaip.environment.file_repair import py_replace_function
from xaip.environment.schema_learning import valid_schema_record, schema_core, instantiate
from xaip.environment.atomic_files import atomic_bytes
from xaip.environment.learning_synthesis import _example_arguments
from xaip.environment.python_sandbox import run_python_tool_graph
from xaip.environment.tool_composition import (validate_shape as validate_composition_shape,
    binding as composition_binding, resolve_graph as resolve_tool_graph,
    runtime_metadata as composition_runtime_metadata, source_bindings as composition_source_bindings,
    composition_examples as validate_composition_examples)


def accelerator_status():
    """Expose measured local native acceleration through the approved facade."""
    from xaip.environment.rust_accelerator import accelerator_status as status
    return status()


def rank_linear_batch(rows, weights, bias=0.0, *, use_native=True):
    from xaip.environment.rust_accelerator import rank_linear_batch as rank
    return rank(rows, weights, bias, use_native=use_native)


def rank_mlp_batch(rows, input_weights, hidden_bias, output_weights, output_bias=0.0, *, use_native=True):
    from xaip.environment.rust_accelerator import rank_mlp_batch as rank
    return rank(rows, input_weights, hidden_bias, output_weights, output_bias, use_native=use_native)


def hash_and_score_candidates(feature_rows, weights, bias=0.0, use_native=True):
    """Hash current named features and score them through the approved boundary."""
    import sys
    if type(use_native) is not bool:
        raise ValueError("use_native must be Boolean")
    # Python 3.12+ changed built-in float sum; preserve that interpreter's
    # exact projection/score semantics with the reference implementation.
    if use_native and sys.version_info[:2] < (3, 12):
        try:
            from xaip.environment.rust_accelerator import hash_and_score_candidates as score
            return score(feature_rows, weights, bias, use_native=True)
        except (ImportError, PermissionError):
            pass
    from xaip.learning.native_ranker import _python_hash_and_score_candidates
    return _python_hash_and_score_candidates(feature_rows, weights, bias)


def _canonical_plan_bytes(value):
    """Validate bounded JSON without allowing cycles or non-string object keys."""
    import json
    pending, count = [(value, 0)], 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if count > 100000 or depth > 32:
            raise ValueError("workspace plan JSON exceeds structural bounds")
        if item is None or type(item) is bool:
            continue
        if type(item) is str:
            if len(item) > 1048576:
                raise ValueError("workspace plan string exceeds bounds")
        elif type(item) is int:
            if item.bit_length() > 4096:
                raise ValueError("workspace plan integer exceeds bounds")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("workspace plan requires finite numbers")
        elif type(item) is list:
            if len(item) > 100000:
                raise ValueError("workspace plan list exceeds bounds")
            pending.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            if len(item) > 100000 or any(type(key) is not str for key in item):
                raise ValueError("workspace plan objects require bounded string keys")
            pending.extend((child, depth + 1) for child in item.keys())
            pending.extend((child, depth + 1) for child in item.values())
        else:
            raise ValueError("workspace plan must be JSON-safe")
    try:
        data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid workspace plan JSON") from error
    if len(data) > 4 * 1048576:
        raise ValueError("workspace plan JSON exceeds byte bounds")
    return data


def simulate_workspace_plan_hash(value, use_native=True):
    """Return SHA256 of canonical UTF-8 JSON, with exact isolated fallback."""
    if type(use_native) is not bool:
        raise ValueError("use_native must be Boolean")
    data = _canonical_plan_bytes(value)
    if use_native:
        try:
            from xaip.environment.rust_accelerator import _hash_canonical_plan_bytes
            return _hash_canonical_plan_bytes(data)
        except (ImportError, PermissionError):
            pass
    import hashlib
    return hashlib.sha256(data).hexdigest()


def verify_system1_proposal(agent, proposal, **context):
    """Expose finite proposal checking through the audited tools facade."""
    from xaip.environment.proposal_airlock import verify
    return verify(agent, proposal, **context)


def reserve_search_candidate():
    """Reserve a local proposal evaluation in an active environment search."""
    from xaip.environment.search_budget import reserve_candidate
    reserve_candidate()


def verify_proposal_cases(source, name, examples, budget):
    """Recheck common candidate observations at the shared airlock boundary."""
    from xaip.environment.proposal_airlock import _cases
    return _cases(source, name, examples, budget)


def proposal_containment_zone(root, definition):
    """Create the existing owned filesystem transaction environment."""
    from xaip.environment.containment import ContainmentZone
    return ContainmentZone(root, definition)


_TYPE_TAGS = frozenset({"any", "bool", "int", "float", "number", "str", "list", "dict", "tuple", "set", "none", "container"})


def valid_dataflow_evidence(evidence, source, function, tests, resolver, updates):
    """Expose checked intervention evidence through the audited tools facade."""
    from xaip.environment.dataflow_repair import valid_dataflow_evidence as validate
    return validate(evidence, source, function, tests, resolver, updates)


def bounded_python_value(value):
    """Check inert values through the shared sandbox resource boundary."""
    _Budget().value(value)


def compaction_register_zone(agent, zone):
    """Retain weak cache owners for explicit hygiene without extending lifetimes."""
    try:
        reference = weakref.ref(zone)
    except TypeError:
        return
    references = [item for item in getattr(agent, '_compaction_zones', ()) if item() is not None]
    if not any(item() is zone for item in references):
        references.append(reference)
    agent._compaction_zones = references


def valid_type_sig(signature):
    """Validate inert bounded type metadata before any ranking consumer uses it."""
    return (isinstance(signature, dict) and set(signature) == {"arity", "inputs", "output"}
            and type(signature["arity"]) is int and 1 <= signature["arity"] <= 16
            and isinstance(signature["inputs"], list) and len(signature["inputs"]) == signature["arity"]
            and all(isinstance(tag, str) and tag in _TYPE_TAGS for tag in signature["inputs"])
            and isinstance(signature["output"], str) and signature["output"] in _TYPE_TAGS)


def _value_type_tag(value):
    return {type(None): "none", bool: "bool", int: "int", float: "float", str: "str",
            list: "list", dict: "dict"}.get(type(value), "any")


def infer_tool_type_sig(examples, param_names=None):
    """Describe the first finite observation without executing untrusted code."""
    params = validate_tool_examples(examples, param_names)
    first = examples[0]
    supplied = first.get("args", [])
    values = list(supplied) + [first.get("kwargs", {})[name] for name in params[len(supplied):]]
    return {"arity": len(params), "inputs": [_value_type_tag(value) for value in values],
            "output": _value_type_tag(first["expected"])}


def concept_core(content):
    """Extract the exact immutable identity, preserving legacy expression hashes."""
    core = {name: content[name] for name in ("arity", "template")}
    if content.get("kind") == "imperative_loop":
        core.update(kind="imperative_loop", type_sig=copy.deepcopy(content["type_sig"]))
    return core


def _inferred_concept_signature(concept):
    signature = infer_concept_type_sig(concept)
    if not valid_type_sig(signature) or signature["arity"] != concept["arity"]:
        raise ValueError("invalid inferred concept type signature")
    return copy.deepcopy(signature)


def _concept_source(concept):
    return concept_function_source("concept", ["p" + str(index) for index in range(concept["arity"])], concept)


def _normalized_type(tag):
    return "number" if tag in {"int", "float", "number"} else tag


def _type_priority(signature, observations):
    if signature["arity"] != observations["arity"]:
        return 2
    unknown = False
    for expected, observed in zip(signature["inputs"] + [signature["output"]],
                                  observations["inputs"] + [observations["output"]]):
        expected, observed = _normalized_type(expected), _normalized_type(observed)
        if expected == "any" or observed == "any":
            unknown = True
        elif expected == "container" and observed in {"list", "dict", "tuple", "set"}:
            unknown = True
        elif expected != observed:
            return 2
    return 1 if unknown else 0


def rank_concepts_for_examples(concepts, examples, intent_hint=None):
    """Order exact shapes, then unknown compatible shapes, then mismatches."""
    if not isinstance(concepts, list) or len(concepts) > 512:
        raise ValueError("concepts must be a bounded list")
    intent = set(validate_intent(intent_hint))
    observations = infer_tool_type_sig(examples)
    ranked, identities = [], set()
    for original in concepts:
        if not isinstance(original, dict):
            raise ValueError("invalid synthesis concept")
        if "content" in original:
            if not valid_concept_record(original):
                raise ValueError("invalid synthesis concept record")
            content, identity = original["content"], original["id"]
        else:
            fields = {"id", "concept_id", "arity", "template", "kind", "type_sig", "uses", "times_used", "keywords"}
            if (not {"arity", "template"} <= original.keys() or original.keys() - fields
                    or type(original["arity"]) is not int or not 1 <= original["arity"] <= 16
                    or not isinstance(original["template"], str) or len(original["template"]) > 100000
                    or "kind" in original and original["kind"] != "imperative_loop"
                    or original.get("kind") == "imperative_loop" and "type_sig" not in original):
                raise ValueError("invalid synthesis concept")
            content = original
            core = concept_core(content)
            if extract_ast_concepts(_concept_source(core)) != [core]:
                raise ValueError("invalid canonical synthesis concept")
            identity = original.get("concept_id", original.get("id", "CONCEPT|" + sha(canon(core))[:16]))
        if (not isinstance(identity, str) or not identity or identity in identities
                or any(type(content[field]) is not int or not 0 <= content[field] <= 2**63 - 1
                       for field in ("uses", "times_used") if field in content)):
            raise ValueError("invalid synthesis concept identity or usage")
        identities.add(identity)
        core = concept_core(content)
        signature = _inferred_concept_signature(core)
        if "type_sig" in content and (not valid_type_sig(content["type_sig"]) or content["type_sig"] != signature):
            raise ValueError("concept type signature does not match its syntax")
        used = content.get("times_used", content.get("uses", 0))
        if 'keywords' in content and not valid_keywords(content['keywords']):
            raise ValueError('invalid concept keywords')
        overlap = len(intent & set(content.get('keywords', [])))
        ranked.append(((_type_priority(signature, observations), -overlap, -used, identity), copy.deepcopy(original)))
    ranked.sort(key=lambda item: item[0])
    return [item[1] for item in ranked]


def validate_tool_examples(examples, param_names=None):
    """Validate a trusted example contract before evaluating untrusted source."""
    return _tool_examples(examples, param_names)


def verify_python_tool(name, source, examples, param_names=None):
    """Re-verify one exact untrusted definition against finite-JSON examples."""
    return synthesize_python_tool(name, examples, param_names, 1, source)


def normalize_tool_name(name):
    if not isinstance(name, str):
        raise ValueError("tool name must be a public lowercase identifier")
    name = name.lower()
    if re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
        raise ValueError("tool name must be a public lowercase identifier")
    # The syntax validator also rejects keywords and private identifiers.
    python_tool_definition(f"def {name}(x):\n    return x\n", name)
    return name


def valid_tool_record(record, name):
    """Check typed envelope, source signature and exact empirical counters."""
    if (not isinstance(record, dict) or record.get("type") != "python_tool"
            or record.get("kind", "python_tool") != "python_tool"
            or not isinstance(record.get("id"), str) or not record["id"]
            or not isinstance(record.get("relations"), dict)
            or {"invalidated", "superseded_by"} & record["relations"].keys()
            or not isinstance(record.get("source"), str) or not record["source"]
            or not isinstance(record.get("provenance"), list) or not record["provenance"]
            or any(not isinstance(item, str) or not item for item in record["provenance"])
            or any(type(record.get(field)) is not int or not minimum <= record[field] <= 2**63 - 1
                   for field, minimum in (("version", 1), ("timestamp", 0), ("n_evidence", 1)))
            or record["n_evidence"] < len(record["provenance"])):
        return False
    for field in ("confidence", "reliability"):
        value = record.get(field)
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
            return False
    content = record.get("content")
    fields = {"name", "params", "source", "examples", "examples_verified", "succ", "n"}
    if (not isinstance(content, dict) or not fields <= content.keys()
            or content.keys() - fields - {"type_sig", "times_used", "keywords", "epistemic_status", "preconditions", "postconditions", "verification_scope", "dependencies", "composition_schema"} or content["name"] != name
            or 'keywords' in content and not valid_keywords(content['keywords'])
            or not isinstance(content["params"], list)
            or not isinstance(content["examples"], list) or not 1 <= len(content["examples"]) <= 16
            or any(type(content[field]) is not int or not minimum <= content[field] <= 2**63 - 1
                   for field, minimum in (("examples_verified", 1), ("succ", 0), ("n", 1)))):
        return False
    if (content["examples_verified"] < len(content["examples"]) or content["succ"] > content["n"]
            or not math.isclose(record["reliability"], (content["succ"] + 1) / (content["n"] + 2),
                                rel_tol=0, abs_tol=1e-12)):
        return False
    try:
        if 'dependencies' in content or 'composition_schema' in content:
            from xaip.environment.tool_composition import validate_shape
            validate_shape(content)
        if 'epistemic_status' in content and content['epistemic_status'] != 'verified_execution':
            return False
        if 'preconditions' in content:
            from xaip.environment.preconditions import stored_preconditions_match
            patterns = [] if 'dependencies' in content else extract_ast_concepts(content['source'])
            if len(patterns) == 1 and not stored_preconditions_match(content, patterns[0]) or len(patterns) != 1 and content['preconditions'] != []:
                return False
        if 'postconditions' in content:
            from xaip.environment.preconditions import validate_postconditions
            validate_postconditions(content['postconditions'], len(content['params']))
        validate_function_tests(content["examples"])
        for case in content["examples"]:
            _check_json(case.get("args", []))
            _check_json(case.get("kwargs", {}))
            _check_json(case["expected"])
        if "times_used" in content and (type(content["times_used"]) is not int or not 0 <= content["times_used"] <= 2**63 - 1):
            return False
        if "type_sig" in content and (not valid_type_sig(content["type_sig"])
                or content["type_sig"] != infer_tool_type_sig(content["examples"], content["params"])):
            return False
        return normalize_tool_name(name) == name and bool(python_tool_definition(content["source"], name, content["params"]))
    except (ValueError, TypeError, RecursionError):
        return False


def _resolve_tool_envelope(agent, name):
    """Follow authenticated memory recovery links, rejecting cycles/aliases."""
    try:
        name = normalize_tool_name(name)
    except ValueError:
        return None
    key, seen = "TOOL|" + name, set()
    for _ in range(64):
        if key in seen:
            return None
        seen.add(key)
        record = agent.k.store.get("procedural", key)
        if (not isinstance(record, dict) or record.get("id") != key or record.get("type") != "python_tool"
                or not isinstance(record.get("relations"), dict) or not isinstance(record.get("content"), dict)
                or record["content"].get("name") != name):
            return None
        target = record["relations"].get("superseded_by")
        if target is not None:
            if not isinstance(target, str) or not target:
                return None
            key = target
            continue
        if not agent.mem.valid(record) or not valid_tool_record(record, name):
            return None
        if "type_sig" in record["content"]:
            return record
        result = copy.deepcopy(record)
        result["content"]["type_sig"] = infer_tool_type_sig(result["content"]["examples"], result["content"]["params"])
        return result
    return None


def resolve_tool(agent, name):
    """Resolve legacy records and reject stale transitive composition bindings."""
    record = _resolve_tool_envelope(agent, name)
    if record is not None and 'dependencies' in record['content']:
        try:
            from xaip.environment.tool_composition import resolve_graph
            resolve_graph(agent, record)
        except (ValueError, TypeError, RuntimeError, RecursionError):
            return None
    return record


def compose_tool(agent, name, examples, param_names=None, *, max_candidates=64,
                 max_steps=100000, timeout_seconds=5.0, ranking=None, promote=True):
    """Search verified TOOL primitives under finite candidate/step/time budgets."""
    from xaip.environment.tool_composition import compose
    return compose(agent, name, examples, param_names, max_candidates=max_candidates,
                   max_steps=max_steps, timeout_seconds=timeout_seconds, ranking=ranking, promote=promote)


def execute_stored_tool(agent, name, args=None, kwargs=None, *, max_steps=100000, timeout_seconds=5.0):
    """Invoke authenticated dependencies in the same guest interpreter."""
    agent.k.store.verify_integrity()
    record = resolve_tool(agent, name)
    if record is None:
        raise ValueError('unknown or invalid stored Python tool')
    if 'dependencies' not in record['content']:
        from xaip.environment.python_sandbox import _execution_namespace, call_python_case
        budget = HardBudget(max_steps, timeout_seconds=timeout_seconds)
        args = [] if args is None else args
        kwargs = {} if kwargs is None else kwargs
        if (not isinstance(args, list) or not isinstance(kwargs, dict)
                or any(not isinstance(key, str) for key in kwargs)):
            raise ValueError('invalid sandboxed Python function call')
        try:
            budget.charge()
            tree = safe_python_ast(record['content']['source'])
            runtime = _Budget(budget)
            runtime.value(args)
            runtime.value(kwargs)
            namespace = _execution_namespace(tree, runtime)
            return call_python_case(namespace, runtime, record['content']['name'],
                                    {'args': args, 'kwargs': kwargs})
        except Exception as error:
            if budget.exhausted:
                raise RuntimeError('stored tool execution exceeded ' + budget.exhaustion + ' budget') from error
            raise ValueError('sandboxed Python function execution failed') from error
    from xaip.environment.tool_composition import execute
    return execute(agent, record, args, kwargs, max_steps=max_steps, timeout_seconds=timeout_seconds)


def tool_execution_bundle(agent, record):
    """Produce an inert current dependency snapshot for an owned task zone."""
    from xaip.environment.tool_composition import resolve_graph, validate_bundle
    bundle = {'root_id': record['id'], 'records': copy.deepcopy(resolve_graph(agent, record))}
    validate_bundle(bundle)
    return bundle


def known_tools(agent):
    records = {}
    for key in agent.k.store.keys("procedural", "TOOL|"):
        name = key.removeprefix("TOOL|")
        record = resolve_tool(agent, name)
        if record is not None:
            records[record["id"]] = record
    return [records[key] for key in sorted(records)]


def _valid_learning_envelope(record, kind, prefix):
    if (not isinstance(record, dict) or record.get("type") != kind or record.get("kind") != kind
            or not isinstance(record.get("id"), str)
            or re.fullmatch(re.escape(prefix) + r"[0-9a-f]{16}", record["id"]) is None
            or not isinstance(record.get("relations"), dict)
            or {"invalidated", "superseded_by"} & record["relations"].keys()
            or not isinstance(record.get("content"), dict)
            or not isinstance(record.get("source"), str) or not record["source"]
            or not isinstance(record.get("provenance"), list) or not record["provenance"]
            or any(not isinstance(item, str) or not item for item in record["provenance"])
            or any(type(record.get(field)) is not int or not minimum <= record[field] <= 2**63 - 1
                   for field, minimum in (("version", 1), ("timestamp", 0), ("n_evidence", 1)))
            or record["n_evidence"] < len(record["provenance"])):
        return False
    return all(type(record.get(field)) in (int, float) and 0 <= record[field] <= 1
               and math.isfinite(record[field]) for field in ("confidence", "reliability"))


def valid_concept_record(record):
    """Revalidate canonical learned syntax and its exact content identity."""
    if not _valid_learning_envelope(record, "code_concept", "CONCEPT|"):
        return False
    content = record["content"]
    fields = {"arity", "template", "origin", "source_sha256", "uses"}
    if (not fields <= content.keys() or content.keys() - fields - {"kind", "type_sig", "times_used", "keywords", "knowledge_provenance", "epistemic_status", "preconditions", "postconditions", "verification_scope"}
            or 'keywords' in content and not valid_keywords(content['keywords'])
            or "kind" in content and content["kind"] != "imperative_loop"
            or content.get("kind") == "imperative_loop" and "type_sig" not in content
            or type(content["arity"]) is not int or not 1 <= content["arity"] <= 16
            or type(content["uses"]) is not int or not 0 <= content["uses"] <= 2**63 - 1
            or not isinstance(content["origin"], str) or not content["origin"].strip()
            or not isinstance(content["template"], str) or len(content["template"]) > 100000
            or not isinstance(content["source_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", content["source_sha256"]) is None):
        return False
    if "times_used" in content and (type(content["times_used"]) is not int or not 0 <= content["times_used"] <= 2**63 - 1):
        return False
    concept = concept_core(content)
    if 'epistemic_status' in content and content['epistemic_status'] not in ('source_claim', 'verified_execution'):
        return False
    if 'preconditions' in content:
        from xaip.environment.preconditions import stored_preconditions_match
        try:
            if not stored_preconditions_match(content, concept):
                return False
        except (ValueError, TypeError, RecursionError):
            return False
    if 'postconditions' in content:
        from xaip.environment.preconditions import validate_postconditions
        try:
            validate_postconditions(content['postconditions'], content['arity'])
        except (ValueError, TypeError, RecursionError):
            return False
    if 'knowledge_provenance' in content:
        from xaip.cognition.knowledge import valid_source_provenance
        if not valid_source_provenance(content['knowledge_provenance']):
            return False
    if record["id"] != "CONCEPT|" + sha(canon(concept))[:16]:
        return False
    try:
        if "type_sig" in content and (not valid_type_sig(content["type_sig"])
                or content["type_sig"] != _inferred_concept_signature(concept)):
            return False
        if content.get("kind") == "imperative_loop":
            return extract_ast_concepts(_concept_source(concept)) == [concept]
        params = ", ".join("p" + str(i) for i in range(content["arity"]))
        return extract_ast_concepts(f"def concept({params}):\n    return {content['template']}\n") == [concept]
    except (ValueError, TypeError, RuntimeError, RecursionError, OverflowError):
        return False


def valid_mistake_record(record):
    """Validate typed, finite counterexample lessons before any consumer cites them."""
    if not _valid_learning_envelope(record, "mistake_lesson", "MISTAKE|"):
        return False
    content = record["content"]
    if (set(content) != {"tool_or_func", "failure_kind", "counterexample_args", "guard_applied", "resolved"}
            or any(not isinstance(content[name], str) or not content[name] or len(content[name]) > 256
                   for name in ("tool_or_func", "failure_kind"))
            or not isinstance(content["counterexample_args"], list)
            or len(content["counterexample_args"]) > 16 or type(content["resolved"]) is not bool
            or content["guard_applied"] is not None and (not isinstance(content["guard_applied"], str)
                or not content["guard_applied"] or len(content["guard_applied"]) > 100000)):
        return False
    try:
        _check_json(content)
        return record["id"] == "MISTAKE|" + sha(canon(content))[:16]
    except (ValueError, TypeError, RecursionError, OverflowError):
        return False


def known_concepts(agent, arity=None):
    if arity is not None and (type(arity) is not int or not 1 <= arity <= 16):
        return []
    result = []
    for key in agent.k.store.keys("semantic", "CONCEPT|"):
        record = agent.k.store.get("semantic", key)
        if valid_concept_record(record) and record["id"] == key and (arity is None or record["content"]["arity"] == arity):
            if "type_sig" not in record["content"]:
                # Enrich old records without unaudited writes. Existing typed
                # records retain the legacy live-record integrity contract.
                record = copy.deepcopy(record)
                record["content"]["type_sig"] = _inferred_concept_signature(concept_core(record["content"]))
            result.append(record)
    return sorted(result, key=lambda record: record["id"])


def curriculum_call(source, name, args):
    """Generate a finite-JSON practice observation through the sandbox only."""
    result = py_call_function(source.encode("utf-8"), name, args)
    _check_json(result)
    return result


def curriculum_tests(source, name, examples):
    """Check a complete bounded practice set through the sandbox interpreter."""
    return py_function_tests(source.encode("utf-8"), name, examples)


def _validate_curriculum_exercise(exercise):
    """Check the complete promotion contract before creating any memory record."""
    fields = {"kind", "name", "source", "reference_source", "params", "training", "heldout",
              "concept_ids", "mistake_ids", "lessons", "concept"}
    if (not isinstance(exercise, dict) or set(exercise) != fields
            or exercise["kind"] not in {"harden", "compose"}
            or not isinstance(exercise["name"], str)
            or re.fullmatch(r"auto_[0-9a-f]{8}", exercise["name"]) is None
            or not isinstance(exercise["concept"], dict)
            or set(exercise["concept"]) != {"arity", "template"}
            or type(exercise["concept"]["arity"]) is not int
            or exercise["concept"]["arity"] not in (1, 2)
            or exercise["params"] != ["p" + str(i) for i in range(exercise["concept"]["arity"])]
            or not isinstance(exercise["source"], str)
            or exercise["reference_source"] != exercise["source"]):
        raise ValueError("invalid curriculum exercise contract")
    if extract_ast_concepts(exercise["source"]) != [exercise["concept"]]:
        raise ValueError("curriculum reference must describe its concept")
    python_tool_definition(exercise["source"], exercise["name"], exercise["params"])
    keys = []
    for field in ("training", "heldout"):
        cases = exercise[field]
        if not isinstance(cases, list) or not 3 <= len(cases) <= 8:
            raise ValueError("curriculum requires bounded training and heldout sets")
        validate_tool_examples(cases, exercise["params"])
        if any(set(case) != {"args", "expected"} for case in cases):
            raise ValueError("curriculum cases require positional finite observations")
        inputs = [canon(case["args"]) for case in cases]
        if len(inputs) != len(set(inputs)):
            raise ValueError("curriculum observations must use unique inputs")
        keys.append(set(inputs))
    if keys[0] & keys[1]:
        raise ValueError("curriculum heldout inputs must be disjoint from training")
    for field, pattern in (("concept_ids", r"CONCEPT\|[0-9a-f]{16}"),
                           ("mistake_ids", r"MISTAKE\|[0-9a-f]{16}")):
        ids = exercise[field]
        if (not isinstance(ids, list) or len(ids) > 16
                or any(not isinstance(key, str) or re.fullmatch(pattern, key) is None for key in ids)
                or ids != sorted(set(ids))):
            raise ValueError("invalid curriculum evidence identifiers")
    if len(exercise["concept_ids"]) != (1 if exercise["kind"] == "harden" else 2):
        raise ValueError("curriculum requires its exact constituent concepts")
    lessons = exercise["lessons"]
    if (not isinstance(lessons, list) or len(lessons) > 16
            or exercise["kind"] == "harden" and not lessons
            or exercise["kind"] == "compose" and lessons):
        raise ValueError("invalid curriculum boundary lessons")
    examples = exercise["training"] + exercise["heldout"]
    for lesson in lessons:
        if (not isinstance(lesson, dict)
                or set(lesson) != {"failure_kind", "counterexample_args", "guard_applied", "resolved"}
                or not isinstance(lesson["failure_kind"], str) or not 1 <= len(lesson["failure_kind"]) <= 256
                or not isinstance(lesson["guard_applied"], str) or not 1 <= len(lesson["guard_applied"]) <= 100000
                or lesson["resolved"] is not True
                or not isinstance(lesson["counterexample_args"], list)
                or not any(case["args"] == lesson["counterexample_args"] for case in examples)):
            raise ValueError("invalid curriculum boundary lesson")
        _check_json(lesson)
    return copy.deepcopy(examples)


def promote_curriculum_tool(agent, result, exercise):
    """Retain one completely verified practice with existing learner attribution."""
    if not agent.k.config["learning_enabled"]:
        return None
    agent.k.store.verify_integrity()
    examples = _validate_curriculum_exercise(exercise)
    if (not isinstance(result, dict) or result.get("name") != exercise["name"]
            or result.get("params") != exercise["params"] or not isinstance(result.get("source"), str)):
        raise ValueError("invalid curriculum synthesis result")
    name, concept = exercise["name"], exercise["concept"]
    if len(examples) > 16 or not examples:
        raise ValueError("curriculum examples must be bounded")
    verified = verify_python_tool(name, result["source"], examples, exercise["params"])
    if verified["source"] != result["source"]:
        raise ValueError("curriculum tool must be canonical")
    if extract_ast_concepts(result["source"]) != [concept]:
        raise ValueError("curriculum concept does not describe the verified tool")
    parents = sorted(set(exercise["concept_ids"]))
    for key in parents:
        record = agent.k.store.get("semantic", key)
        if (not valid_concept_record(record) or record["id"] != key
                or record["content"]["uses"] >= 2**63 - 1):
            raise ValueError("invalid curriculum concept provenance")
    for key in exercise["mistake_ids"]:
        record = agent.k.store.get("semantic", key)
        if not valid_mistake_record(record) or record["id"] != key:
            raise ValueError("invalid curriculum mistake provenance")
    concept_id = "CONCEPT|" + sha(canon(concept))[:16]
    previous = agent.k.store.get("semantic", concept_id)
    if previous is not None and not valid_concept_record(previous):
        raise ValueError("invalid existing curriculum concept")
    tool_id = "TOOL|" + name
    if agent.k.store.get("procedural", tool_id) is not None:
        raise ValueError("curriculum must not overwrite an existing tool")
    eid = agent.mem.store("LEARNING", "episodic", "curriculum_exercise",
        {"kind": exercise["kind"], "tool": tool_id, "concept": concept_id,
         "training_verified": len(exercise["training"]), "heldout_verified": len(exercise["heldout"]),
         "source_sha256": sha(result["source"]), "examples_sha256": sha(canon(examples))},
        source="self_train", provenance=parents, reason="curriculum_exercise_verified")
    mistake_ids = sorted(set(exercise["mistake_ids"] + agent.learner.record_mistakes(
        name, exercise["lessons"], evidence=[eid] + parents)))
    agent.learner._use_concepts(parents, [eid])
    if previous is None:
        content = dict(concept, origin="self_train", source_sha256=sha(result["source"]), uses=0,
                       type_sig=_inferred_concept_signature(concept))
        agent.mem.store("LEARNING", "semantic", "code_concept", content,
            source="self_train", provenance=[eid] + parents + mistake_ids,
            reason="curriculum_concept_learned", key=concept_id)
        record = dict(agent.k.store.get("semantic", concept_id), kind="code_concept")
        agent.k.store.write("LEARNING", "semantic", concept_id, record,
            "curriculum_concept_kind_bound", [eid])
    evidence = sorted(set([eid, concept_id] + parents + mistake_ids))
    content = {"name": name, "params": list(result["params"]), "source": result["source"],
               "examples": examples, "examples_verified": len(examples), "succ": 1, "n": 1,
               "type_sig": infer_tool_type_sig(examples, result["params"])}
    agent.mem.store("LEARNING", "procedural", "python_tool", content,
        source="self_train", provenance=evidence, reason="curriculum_tool_invented",
        key=tool_id, reliability=2/3)
    record = dict(agent.k.store.get("procedural", tool_id), kind="python_tool")
    agent.k.store.write("LEARNING", "procedural", tool_id, record,
        "curriculum_tool_kind_bound", [eid])
    return {"tool_id": tool_id, "concept_id": concept_id, "mistake_ids": mistake_ids,
            "evidence": sorted(set(evidence + [tool_id]))}


def run_curriculum(agent, max_exercises=4):
    """Public pure-cognition boundary for deterministic curriculum practice."""
    from xaip.curriculum import run_curriculum as run
    return run(agent, max_exercises)


def execute_workspace_program(agent, action, *, max_candidates=24, max_steps=100000,
                              timeout_seconds=1.5, learning_enabled=False):
    """Approved environment boundary for an explicitly grounded TOOL program."""
    from xaip.environment.workspace_program_runtime import execute_workspace_program as execute
    return execute(agent, action, max_candidates=max_candidates, max_steps=max_steps,
                   timeout_seconds=timeout_seconds, learning_enabled=learning_enabled)


def process_verified_table_results(results, operations, *, max_steps=100000):
    """Bounded deterministic derivations retain their original query records."""
    from xaip.language.workspace_table_queries import process_table_results
    return process_table_results(results, operations, max_steps=max_steps)


def verify_ordered_repair_checks(patches, contracts, ordered_checks, *, max_steps=100000,
                                 timeout_seconds=1.5):
    """Approved environment boundary for actual ordered staged-source checks."""
    from xaip.environment.ordered_repair_runtime import verify_ordered_repair_checks as verify
    return verify(patches, contracts, ordered_checks, max_steps=max_steps, timeout_seconds=timeout_seconds)
