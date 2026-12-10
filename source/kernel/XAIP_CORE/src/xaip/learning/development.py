"""LEARNING (development engine). Owns episodic, semantic, procedural.
experience -> prediction error -> credit (the observed (node,label) / rule / skill / experiment) -> memory update
-> belief update -> rule update -> skill update. Every write cites the episodic experience id that caused it.
With config learning_enabled=False no method writes anything (ablation contract)."""
from __future__ import annotations

from typing import List, Optional
import copy
import hashlib
import hmac
import math

from xaip.world_model.model import argmax_next, predicate_delta, goal_signature
from xaip.kernel.kernel import canon, sha, normalize_auth_key, IntegrityError, _check_json
from xaip.python_tools import (normalize_tool_name, synthesize_python_tool, resolve_tool, verify_python_tool,
                               known_tools)

OWNER = "LEARNING"


class Learner:
    def __init__(self, kernel, memory, wm):
        self.k, self.mem, self.wm = kernel, memory, wm

    @property
    def enabled(self) -> bool:
        return self.k.config["learning_enabled"]

    def record_mistakes(self, name, lessons, evidence=None):
        """Retain bounded counterexamples as content-addressed audited lessons."""
        if not self.enabled or not lessons:
            return []
        self.k.store.verify_integrity()
        if not isinstance(lessons, list) or len(lessons) > 64:
            raise ValueError("mistake lessons must be a bounded list")
        from xaip.python_tools import valid_mistake_record
        prepared, ids = [], []
        for lesson in lessons[:64]:
            if not isinstance(lesson, dict):
                raise ValueError("mistake lesson must be a mapping")
            content = {"tool_or_func": name, "failure_kind": lesson["failure_kind"],
                       "counterexample_args": copy.deepcopy(lesson["counterexample_args"]),
                       "guard_applied": lesson.get("guard_applied"), "resolved": lesson["resolved"]}
            _check_json(content)
            key = "MISTAKE|" + sha(canon(content))[:16]
            probe = {"id": key, "type": "mistake_lesson", "kind": "mistake_lesson",
                     "content": content, "source": "sandbox_counterexample", "relations": {},
                     "version": 1, "timestamp": self.k.meta["tick"], "n_evidence": 1,
                     "provenance": ["synthesis"], "confidence": 1.0, "reliability": 1.0}
            if not valid_mistake_record(probe):
                raise ValueError("invalid mistake lesson")
            previous = self.k.store.get("semantic", key)
            if previous is not None and not valid_mistake_record(previous):
                raise ValueError("invalid existing mistake record")
            prepared.append((key, content))
        for key, content in prepared:
            if self.k.store.get("semantic", key) is not None:
                ids.append(key)
                continue
            eid = self.mem.store(OWNER, "episodic", "mistake_observation", content,
                source="sandbox_counterexample", provenance=evidence or ["synthesis:" + name],
                reason="mistake_observed")
            self.mem.store(OWNER, "semantic", "mistake_lesson", content,
                source="sandbox_counterexample", provenance=[eid], reason="mistake_learned", key=key)
            record = dict(self.k.store.get("semantic", key), kind="mistake_lesson")
            self.k.store.write(OWNER, "semantic", key, record, "mistake_kind_bound", [eid])
            ids.append(key)
        return sorted(set(ids))

    def _use_concepts(self, concept_ids, evidence):
        if not self.enabled:
            return
        from xaip.python_tools import valid_concept_record
        for key in sorted(set(concept_ids)):
            record = self.k.store.get("semantic", key)
            if not valid_concept_record(record):
                raise ValueError("invalid synthesis concept provenance")
            content = dict(record["content"], uses=record["content"]["uses"] + 1)
            if 'times_used' in content:
                content['times_used'] += 1
            self.mem.update(OWNER, "semantic", key, content,
                            reason="concept_used", evidence=evidence)

    def invent_tool(self, name, examples, param_names=None, max_candidates=128, candidate_source=None,
                    intent_hint=None, *, max_steps=100000, input_domain=None, oracle=None, active_inquiry=None):
        if active_inquiry is not None and type(active_inquiry) is not bool:
            raise ValueError('active_inquiry must be a Boolean or None')
        self.k.store.verify_integrity()
        from xaip.cognition.keywords import validate_intent, keyword_tokens
        validate_intent(intent_hint)
        name = normalize_tool_name(name)
        from xaip.python_tools import known_concepts, validate_tool_examples
        params = validate_tool_examples(examples, param_names)
        from xaip.python_tools import tool_postconditions, merge_postconditions, check_postconditions
        supplied_contracts = tool_postconditions(candidate_source, name) if candidate_source is not None else []
        for case in examples if supplied_contracts else []:
            values = list(case.get('args', [])) + [case.get('kwargs', {})[p] for p in params[len(case.get('args', [])):]]
            bindings = {'p' + str(i): value for i, value in enumerate(values)}
            if check_postconditions(supplied_contracts, bindings, case['expected'])['status'] != 'ok':
                raise ValueError('tool examples violate or cannot check the supplied output contract')
        concepts = [dict({key: record['content'][key] for key in
                         ('arity', 'template', 'kind', 'type_sig', 'uses', 'times_used', 'keywords') if key in record['content']}, id=record["id"])
                    for record in known_concepts(self, len(params))]
        # Whole validated tool retrieval is available independently of hints
        # and includes reinvention of the remembered tool's own name.
        from xaip.python_tools import extract_ast_concepts, infer_concept_type_sig
        for record in known_tools(self):
            if len(record['content']['params']) != len(params):
                continue
            try:
                patterns = extract_ast_concepts(record['content']['source'])
            except ValueError:
                continue
            if len(patterns) == 1:
                pattern = patterns[0]
                concepts.append(dict(pattern, id=record['id'], type_sig=infer_concept_type_sig(pattern),
                                     keywords=record['content'].get('keywords', keyword_tokens(record['content']['name']))))
        try:
            controlled = active_inquiry is not None or any(self.k.config[k] for k in
                         ('controlled_synthesis', 'structural_learning', 'search_priors', 'active_inquiry'))
            if controlled:
                from xaip.python_tools import controlled_synthesize, known_schemas
                from xaip.learning.search_prior import load_prior
                result = controlled_synthesize(name, examples, params, max_candidates, candidate_source, concepts,
                           known_schemas(self) if self.k.config['structural_learning'] else [],
                           load_prior(self) if self.k.config['search_priors'] else None,
                           intent_hint, max_steps, input_domain, oracle,
                           self.k.config['active_inquiry'] if active_inquiry is None else active_inquiry,
                           efficient_search=active_inquiry is not None,
                           inquiry_focus=active_inquiry is True or self.k.config['active_inquiry'])
            else:
                if max_steps != 100000 or input_domain is not None or oracle is not None:
                    raise ValueError('explicit budgets/domain/oracle require controlled_synthesis')
                result = synthesize_python_tool(name, examples, params, max_candidates, candidate_source,
                                                concepts=concepts, intent_hint=intent_hint)
        except ValueError as exc:
            self.record_mistakes(name, getattr(exc, "mistakes", []))
            raise
        ambiguity = result.get("ambiguity") or {}
        if (result.get("status") in ("ambiguous", "budget_exhausted") and ambiguity.get("survivors")
                and candidate_source is None
                and oracle is None and (active_inquiry is True or self.k.config["active_inquiry"])):
            if not ambiguity.get('inquiry'):
                return copy.deepcopy(dict(result, status='budget_exhausted', pending_inquiry=False,
                                          tool_id=None, state_hash=self.k.state_hash()))
            survivors = ambiguity.get("survivors") or []
            pending = {"schema": "xaip-pending-inquiry-v1", "status": "pending", "tool_name": name,
                       "params": list(params), "examples": copy.deepcopy(examples),
                       "candidates": [{"source": source} for source in survivors],
                       "inquiry": copy.deepcopy(ambiguity.get("inquiry") or {}),
                       "result": copy.deepcopy(result)}
            if self.enabled:
                self.k.store.write("WORKSPACE", "working", "PENDING_INQUIRY", pending,
                                   "inquiry_pending", ["synthesis:" + name])
            return copy.deepcopy(dict(result, status="ambiguous", pending_inquiry=bool(self.enabled),
                                      tool_id=None, state_hash=self.k.state_hash()))
        from xaip.python_tools import tool_postconditions
        output_contracts = merge_postconditions(len(params), supplied_contracts, tool_postconditions(result['source'], name))
        mistake_ids = self.record_mistakes(name, result.get("mistakes", []))
        concept_ids = result.get("concept_ids", [])
        schema_ids = result.get('schema_ids', [])
        verified_examples = result.get('verified_examples', examples)
        key = "TOOL|" + name
        if self.enabled:
            eid = self.mem.store(OWNER, "episodic", "tool_invention",
                {"tool": name, "examples": len(examples), "candidates_tried": result["candidates_tried"]},
                source="sandbox_synthesis", provenance=["synthesis"], reason="tool_invented")
            evidence = [eid] + sorted(set(concept_ids + schema_ids + mistake_ids + result.get('tool_ids', [])))
            self._use_concepts(concept_ids, [eid])
            content = {"name": name, "params": list(result["params"]), "source": result["source"],
                       "examples": copy.deepcopy(verified_examples[:16]), "examples_verified": len(verified_examples), "succ": 1, "n": 1}
            from xaip.python_tools import infer_tool_type_sig
            content['type_sig'] = infer_tool_type_sig(verified_examples[:16], result['params'])
            content['keywords'] = keyword_tokens(name + ' ' + (intent_hint or ''))
            from xaip.python_tools import concept_preconditions
            from xaip.python_tools import extract_ast_concepts
            patterns = extract_ast_concepts(result['source'])
            from xaip.python_tools import concept_postconditions
            content.update(epistemic_status='verified_execution', verification_scope='finite_examples',
                           postconditions=output_contracts,
                           preconditions=concept_preconditions(patterns[0]) if len(patterns) == 1 else [])
            previous = self.k.store.get("procedural", key)
            if previous is None:
                self.mem.store(OWNER, "procedural", "python_tool", content, source="sandbox_synthesis",
                               provenance=evidence, reason="tool_invented", key=key, reliability=2/3)
            else:
                self.mem.update(OWNER, "procedural", key, content, reason="tool_reinvented", evidence=evidence,
                                reliability=2/3, confidence=1.0, relations={})
            record = dict(self.k.store.get("procedural", key), kind="python_tool")
            self.k.store.write(OWNER, "procedural", key, record, "tool_kind_bound", [eid])
            from xaip.python_tools import induce_schemas
            from xaip.learning.search_prior import record_success
            induce_schemas(self, [key])
            record_success(self, result['source'], verified_examples, params, intent_hint, schema_ids)
        return copy.deepcopy(dict(result, tool_id=key, reliability=2/3, mistake_ids=mistake_ids,
                                  state_hash=self.k.state_hash()))

    def promote_composed_tool(self, name, content, diagnostics, budget=None):
        """Audit pure composition after independent finite verification, before credit."""
        if not self.enabled:
            return None
        self.k.store.verify_integrity()
        from xaip.python_tools import (validate_composition_shape as validate_shape,
            composition_binding as binding, resolve_tool_graph as resolve_graph,
            composition_runtime_metadata as runtime_metadata, _resolve_tool_envelope,
            run_python_tool_graph, values_equal, HardBudget, validate_composition_examples,
            composition_source_bindings as source_bindings)
        if not isinstance(content, dict) or not {'examples', 'params'} <= content.keys():
            raise ValueError('invalid composition promotion content')
        params, _, teaching, unseen = validate_composition_examples(content['examples'], content['params'])
        required_counts = {'teaching_verified': len(teaching), 'unseen_verified': len(unseen)}
        if (not isinstance(diagnostics, dict)
                or any(type(diagnostics.get(field)) is not int or diagnostics[field] != count
                       for field, count in required_counts.items())
                or 'examples_verified' in diagnostics and
                   (type(diagnostics['examples_verified']) is not int
                    or diagnostics['examples_verified'] != len(content['examples']))):
            raise ValueError('composition promotion verification counts are inconsistent')
        validate_shape(content)
        if content['name'] != name:
            raise ValueError('composition promotion name mismatch')
        graph = {}
        for expected in content['dependencies']:
            record = _resolve_tool_envelope(self, expected['name'])
            if record is None or binding(record) != expected:
                raise ValueError('composition dependency changed before promotion')
            graph.update(resolve_graph(self, record))
        sources = {record['content']['name']: record['content']['source'] for record in graph.values()}
        types = runtime_metadata(graph)
        types[name] = (content['params'], content['type_sig']['inputs'], content['type_sig']['output'])
        calls = source_bindings(graph)
        calls[name] = [item['name'] for item in content['dependencies']]
        verification_budget = budget if budget is not None else HardBudget(timeout_seconds=5.0)
        measured = {}
        for field, cases in (('teaching_verified', teaching), ('unseen_verified', unseen)):
            actual = run_python_tool_graph(content['source'], name, cases, sources,
                params=params, type_signatures=types, synthesis=verification_budget, dependency_bindings=calls)
            measured[field] = sum(values_equal(value, case['expected']) for value, case in zip(actual, cases))
            if measured[field] != len(cases) or measured[field] != diagnostics[field]:
                raise ValueError('composition failed independent promotion verification')
        verification_budget.charge()
        key = 'TOOL|' + name
        evidence = sorted(graph)
        eid = self.mem.store(OWNER, 'episodic', 'tool_composition_verified',
            {'tool': name, **measured, 'source_sha256': sha(content['source']),
             'dependencies': copy.deepcopy(content['dependencies'])},
            source='procedural_composition', provenance=evidence, reason='tool_composition_verified')
        stored = copy.deepcopy(dict(content, examples_verified=len(content['examples']), succ=1, n=1,
                                   epistemic_status='verified_execution',
                                   verification_scope='finite_teaching_and_unseen_inputs',
                                   preconditions=[], postconditions=[]))
        if self.k.store.get('procedural', key) is None:
            self.mem.store(OWNER, 'procedural', 'python_tool', stored, source='procedural_composition',
                provenance=[eid] + evidence, reason='tool_composed', key=key, reliability=2/3)
        else:
            self.mem.update(OWNER, 'procedural', key, stored, reason='tool_recomposed',
                evidence=[eid] + evidence, reliability=2/3, confidence=1.0, relations={})
        record = dict(self.k.store.get('procedural', key), kind='python_tool')
        self.k.store.write(OWNER, 'procedural', key, record, 'tool_composition_kind_bound', [eid])
        return key

    def promote_verified_tool(self, name, result, examples, claim_id, extra_evidence=None):
        """Promote an airlock-verified tool with claim and episodic provenance."""
        if not self.enabled:
            return None
        key = "TOOL|" + name
        eid = self.mem.store(OWNER, "episodic", "tool_proposal_verified",
            {"tool": name, "claim": claim_id, "examples": len(examples)},
            source="proposal_airlock", provenance=[claim_id], reason="tool_proposal_verified")
        evidence = [eid, claim_id] + sorted(set(extra_evidence or []))
        self._use_concepts(result.get("concept_ids", []), [eid, claim_id])
        content = {"name": name, "params": list(result["params"]), "source": result["source"],
                   "examples": copy.deepcopy(examples[:16]), "examples_verified": len(examples), "succ": 1, "n": 1}
        from xaip.python_tools import infer_tool_type_sig
        content['type_sig'] = infer_tool_type_sig(examples[:16], result['params'])
        previous = self.k.store.get("procedural", key)
        if previous is None:
            self.mem.store(OWNER, "procedural", "python_tool", content, source="proposal_airlock",
                           provenance=evidence, reason="tool_proposal_promoted", key=key, reliability=2/3)
        else:
            self.mem.update(OWNER, "procedural", key, content, reason="tool_proposal_promoted",
                            evidence=evidence, reliability=2/3, confidence=1.0, relations={})
        record = dict(self.k.store.get("procedural", key), kind="python_tool")
        self.k.store.write(OWNER, "procedural", key, record, "tool_kind_bound", [eid, claim_id])
        return key

    def record_tool_outcome(self, agent, name, success, evidence=None):
        self.k.store.verify_integrity()
        name = normalize_tool_name(name)
        if type(success) is not bool:
            raise TypeError("tool success must be bool")
        if evidence is not None and (not isinstance(evidence, list) or not evidence
                                    or any(not isinstance(item, str) or not item for item in evidence)):
            raise ValueError("tool evidence must be a nonempty list of strings")
        record = resolve_tool(agent, name)
        if record is None:
            raise ValueError("unknown or invalid Python tool")
        content, key = copy.deepcopy(record["content"]), record["id"]
        if self.enabled:
            eid = self.mem.store(OWNER, "episodic", "tool_outcome", {"tool": name, "success": success},
                source="tool_execution", provenance=list(evidence) if evidence is not None else [key], reason="tool_observed")
            content["succ"] += int(success)
            content["n"] += 1
            reliability = (content["succ"] + 1) / (content["n"] + 2)
            self.mem.update(OWNER, "procedural", key, content, reason="tool_outcome", evidence=[eid], reliability=reliability)
        else:
            reliability = record["reliability"]
        return copy.deepcopy({"tool_id": key, "name": name, "succ": content["succ"], "n": content["n"],
                              "reliability": reliability, "state_hash": self.k.state_hash()})

    # ------------------------------------------------------------------ SKILL BUNDLES
    @staticmethod
    def _bundle_body(version, tools, relational_skills):
        return {"schema": "xaip-skill-bundle-v1", "version": version,
                "tools": tools, "relational_skills": relational_skills}

    @staticmethod
    def _bundle_signature(key, body):
        return hmac.new(key, canon(body).encode(), hashlib.sha256).hexdigest()

    def export_skill_bundle(self, version, auth_key=None, min_reliability=0.5):
        """Export canonical verified records with optional HMAC authentication."""
        self.k.store.verify_integrity()
        if isinstance(min_reliability, bool) or not isinstance(min_reliability, (int, float)):
            raise TypeError("min_reliability must be a finite number")
        if not 0.0 <= min_reliability <= 1.0 or not math.isfinite(min_reliability):
            raise ValueError("min_reliability must be between zero and one")
        key = normalize_auth_key(auth_key)
        tools = []
        for record in known_tools(self):
            if record["reliability"] < min_reliability:
                continue
            content = record["content"]
            try:
                verified = verify_python_tool(content["name"], content["source"],
                                              content["examples"], content["params"])
            except (ValueError, TypeError, RuntimeError, RecursionError):
                continue
            if verified["source"] != content["source"]:
                continue
            tools.append({"id": "TOOL|" + content["name"], "name": content["name"],
                          "params": list(content["params"]), "source": content["source"],
                          "examples": copy.deepcopy(content["examples"]),
                          "examples_verified": content["examples_verified"],
                          "succ": content["succ"], "n": content["n"],
                          "reliability": record["reliability"],
                          "provenance": list(record["provenance"])})
        relational_skills = []
        for record in self._consolidation_schemas():
            if record["reliability"] < min_reliability:
                continue
            content = record["content"]
            canonical_id = "R_SKILL|" + sha(canon(content["desired"]))
            if record["id"].startswith("R_SKILL|") and record["id"] != canonical_id:
                continue
            entry = {"id": canonical_id,
                "domain": list(content["domain"]), "desired": copy.deepcopy(content["desired"]),
                "delta_chain": copy.deepcopy(content["delta_chain"]),
                "succ": content["succ"], "n": content["n"], "reliability": record["reliability"],
                "provenance": list(record["provenance"])}
            if content.get("consolidated", False):
                entry["consolidated"] = True
            relational_skills.append(entry)
        tools.sort(key=lambda entry: entry["id"])
        relational_skills.sort(key=lambda entry: entry["id"])
        body = self._bundle_body(version, tools, relational_skills)
        bundle = dict(body, sha256=sha(canon(body)))
        if key is not None:
            bundle["hmac_sha256"] = self._bundle_signature(key, body)
        return copy.deepcopy(bundle)

    @staticmethod
    def _bundle_integrity_error(message, exc=None):
        error = IntegrityError(message)
        if exc is not None:
            error.__cause__ = exc
        return error

    def _validated_tool_entry(self, entry):
        fields = {"id", "name", "params", "source", "examples", "examples_verified",
                  "succ", "n", "reliability", "provenance"}
        try:
            if not isinstance(entry, dict) or set(entry) != fields:
                raise ValueError("invalid tool bundle entry")
            name = normalize_tool_name(entry["name"])
            if entry["id"] != "TOOL|" + name:
                raise ValueError("tool bundle identifier mismatch")
            if (not isinstance(entry["examples"], list) or not 1 <= len(entry["examples"]) <= 16
                    or type(entry["examples_verified"]) is not int
                    or entry["examples_verified"] < len(entry["examples"])
                    or any(type(entry[field]) is not int for field in ("succ", "n"))
                    or entry["succ"] < 0 or entry["n"] < 1 or entry["succ"] > entry["n"]
                    or isinstance(entry["reliability"], bool)
                    or not isinstance(entry["reliability"], (int, float))
                    or not math.isfinite(entry["reliability"]) or not 0 <= entry["reliability"] <= 1
                    or not math.isclose(entry["reliability"], (entry["succ"] + 1) / (entry["n"] + 2),
                                        rel_tol=0, abs_tol=1e-12)
                    or not isinstance(entry["provenance"], list) or not entry["provenance"]
                    or any(not isinstance(item, str) or not item for item in entry["provenance"])):
                raise ValueError("invalid tool proof or reliability")
            verified = verify_python_tool(name, entry["source"], entry["examples"], entry["params"])
            if verified["source"] != entry["source"]:
                raise ValueError("tool bundle source is not canonical")
        except (ValueError, TypeError, RuntimeError, RecursionError) as exc:
            raise self._bundle_integrity_error("tool bundle verification failed", exc)
        return {"name": name, "params": list(entry["params"]), "source": entry["source"],
                "examples": copy.deepcopy(entry["examples"]),
                "examples_verified": entry["examples_verified"],
                "succ": entry["succ"], "n": entry["n"]}

    def _validated_rskill_entry(self, entry):
        from xaip.language.interface import _valid_schema
        fields = {"id", "domain", "desired", "delta_chain", "succ", "n", "reliability", "provenance"}
        if (not isinstance(entry, dict) or set(entry) not in (fields, fields | {"consolidated"})
                or "consolidated" in entry and type(entry["consolidated"]) is not bool):
            raise IntegrityError("invalid relational skill bundle entry")
        content = {name: copy.deepcopy(entry[name]) for name in ("domain", "desired", "delta_chain", "succ", "n")}
        if entry.get("consolidated", False):
            content["consolidated"] = True
        record = {"id": entry["id"], "type": "relational_skill", "content": content,
                  "relations": {}, "provenance": entry["provenance"]}
        reliability = entry["reliability"]
        if (not _valid_schema(record) or entry["id"] != "R_SKILL|" + sha(canon(entry["desired"]))
                or isinstance(reliability, bool) or not isinstance(reliability, (int, float))
                or not math.isfinite(reliability) or not 0 <= reliability <= 1):
            raise IntegrityError("relational skill bundle validation failed")
        return content

    def _import_target(self, key, rtype, identity):
        target, seen = key, set()
        for _ in range(64):
            if target in seen:
                raise IntegrityError("cyclic procedural supersession in import target")
            seen.add(target)
            record = self.k.store.get("procedural", target)
            if record is None:
                return target
            if (not isinstance(record, dict) or record.get("id") != target or record.get("type") != rtype
                    or not isinstance(record.get("relations"), dict)
                    or not isinstance(record.get("content"), dict)
                    or not isinstance(record.get("source"), str) or not record["source"]
                    or not isinstance(record.get("provenance"), list) or not record["provenance"]
                    or any(not isinstance(item, str) or not item for item in record["provenance"])
                    or any(type(record.get(field)) is not int or record[field] < minimum
                           for field, minimum in (("version", 1), ("timestamp", 0), ("n_evidence", 1)))
                    or record["n_evidence"] < len(record["provenance"])):
                raise IntegrityError("malformed procedural import target")
            if (rtype == "python_tool" and record["content"].get("name") != identity
                    or rtype == "relational_skill" and record["content"].get("desired") != identity):
                raise IntegrityError("procedural import identity mismatch")
            successor = record["relations"].get("superseded_by")
            if successor is None:
                return target
            if not isinstance(successor, str) or not successor:
                raise IntegrityError("invalid procedural supersession in import target")
            target = successor
        raise IntegrityError("procedural supersession exceeds import bound")

    def _validate_skill_bundle(self, version, bundle, auth_key):
        required = {"schema", "version", "tools", "relational_skills", "sha256"}
        if (not isinstance(bundle, dict) or set(bundle) not in (required, required | {"hmac_sha256"})
                or bundle.get("schema") != "xaip-skill-bundle-v1" or bundle.get("version") != version
                or not isinstance(bundle.get("tools"), list)
                or not isinstance(bundle.get("relational_skills"), list)):
            raise IntegrityError("invalid skill bundle structure or version")
        body = self._bundle_body(version, bundle["tools"], bundle["relational_skills"])
        try:
            _check_json(body)
            expected = sha(canon(body))
        except (TypeError, ValueError, RecursionError) as exc:
            raise self._bundle_integrity_error("skill bundle is not canonical finite JSON", exc)
        digest = bundle["sha256"]
        if (not isinstance(digest, str) or not digest.isascii()
                or not hmac.compare_digest(digest, expected)):
            raise IntegrityError("skill bundle SHA-256 mismatch")
        signed = "hmac_sha256" in bundle
        if auth_key is not None or signed:
            signature = bundle.get("hmac_sha256")
            expected_signature = self._bundle_signature(auth_key, body) if auth_key is not None else None
            if (expected_signature is None or not isinstance(signature, str) or not signature.isascii()
                    or not hmac.compare_digest(signature, expected_signature)):
                raise IntegrityError("skill bundle HMAC mismatch (tampered, missing, or wrong key)")
        tools, rskills, targets = [], [], {}
        tool_ids, rskill_ids = set(), set()
        for entry in bundle["tools"]:
            content = self._validated_tool_entry(entry)
            if entry["id"] in tool_ids:
                raise IntegrityError("duplicate tool in skill bundle")
            tool_ids.add(entry["id"])
            tools.append((entry, content))
            targets[entry["id"]] = self._import_target(entry["id"], "python_tool", entry["name"])
        for entry in bundle["relational_skills"]:
            content = self._validated_rskill_entry(entry)
            if entry["id"] in rskill_ids:
                raise IntegrityError("duplicate relational skill in skill bundle")
            rskill_ids.add(entry["id"])
            rskills.append((entry, content))
            targets[entry["id"]] = self._import_target(entry["id"], "relational_skill", entry["desired"])
        if len(set(targets.values())) != len(targets):
            raise IntegrityError("skill bundle import targets collide")
        return tools, rskills, targets

    def _write_bundle_record(self, key, target, rtype, content, reliability, provenance, eid):
        # Foreign provenance remains bound by the bundle digest in the import event;
        # local records cite only the local episodic event they can actually resolve.
        evidence = [eid]
        existing = self.k.store.get("procedural", target)
        if existing is None:
            self.mem.store(OWNER, "procedural", rtype, content, source="bundle_import",
                           provenance=evidence, reason="skill_bundle_record_imported", key=target,
                           reliability=reliability, confidence=1.0)
        else:
            relations = {name: value for name, value in existing["relations"].items() if name != "invalidated"}
            self.mem.update(OWNER, "procedural", target, content, reason="skill_bundle_record_imported",
                            evidence=evidence, reliability=reliability, confidence=1.0, relations=relations)
        record = dict(self.k.store.get("procedural", target), source="bundle_import")
        if rtype == "python_tool":
            record["kind"] = "python_tool"
        self.k.store.write(OWNER, "procedural", target, record, "skill_bundle_source_bound", [eid])
        return key

    def import_skill_bundle(self, version, bundle, auth_key=None):
        """Validate an entire bundle before one atomic memory-import commit."""
        key = normalize_auth_key(auth_key)
        tools, rskills, targets = self._validate_skill_bundle(version, bundle, key)
        if not self.enabled:
            raise RuntimeError("cannot import skill bundle when learning is disabled")
        digest = bundle["sha256"]
        eid = self.mem.store(OWNER, "episodic", "skill_bundle_import",
            {"schema": bundle["schema"], "version": version, "tools": len(tools),
             "relational_skills": len(rskills), "sha256": digest},
            source="bundle_import", provenance=["bundle:" + digest], reason="skill_bundle_imported")
        imported_tools = [self._write_bundle_record(entry["id"], targets[entry["id"]], "python_tool",
            content, entry["reliability"], entry["provenance"], eid) for entry, content in tools]
        imported_rskills = [self._write_bundle_record(entry["id"], targets[entry["id"]], "relational_skill",
            content, entry["reliability"], entry["provenance"], eid) for entry, content in rskills]
        return {"imported_tools": sorted(imported_tools), "imported_rskills": sorted(imported_rskills)}

    # ------------------------------------------------------------------ NAV
    def register_state_predicates(self, bindings):
        if not isinstance(bindings, dict):
            raise TypeError("predicate bindings must be a dict")
        def name(value):
            return isinstance(value, str) and value.strip() and not any(c in value for c in "|+\r\n")
        # Validate the entire request, including existing bindings, before writes.
        for node, predicates in bindings.items():
            if (not name(node) or not isinstance(predicates, dict) or not predicates
                    or any(not name(k) or type(v) is not bool for k, v in predicates.items())):
                raise ValueError("predicate bindings require valid names and bool vectors")
            rec = self.k.store.get("semantic", f"STATE_PRED|{node}")
            if rec is not None and rec["content"]["predicates"] != predicates:
                raise ValueError("conflicting state predicate binding")
        if not self.enabled or not self.k.config["relational_skills"]:
            return []
        keys = []
        for node, predicates in sorted(bindings.items()):
            key = f"STATE_PRED|{node}"
            if self.k.store.get("semantic", key) is None:
                keys.append(self.mem.store(OWNER, "semantic", "state_predicates", {"predicates": predicates},
                    source="public_registration", provenance=[f"registration:{node}"],
                    reason="predicate_binding", key=key))
        return keys

    def _record_effect(self, s, a, t, eid, event):
        delta = predicate_delta(self.wm.state_predicates(s), self.wm.state_predicates(t))
        if s == t or not delta:
            return []
        key = "F|" + sha(canon(delta))
        rec = self.k.store.get("semantic", key)
        effects = [dict(e) for e in rec["content"]["effects"]] if rec else []
        matching = next((e for e in effects if (e["s"], e["a"], e["t"]) == (s, a, t)), None)
        if matching is None:
            effects.append({"s": s, "a": a, "t": t, "n": 1})
        else:
            matching["n"] += 1
        content = {"delta": delta, "effects": sorted(effects, key=lambda e: (e["s"], e["a"], e["t"]))}
        evidence = [eid, f"STATE_PRED|{s}", f"STATE_PRED|{t}", f"T|{s}|{a}"]
        if rec is None:
            self.mem.store(OWNER, "semantic", "predicate_effect", content, source="observation",
                           provenance=evidence, reason="effect_new", key=key, event=event)
        else:
            self.mem.update(OWNER, "semantic", key, content, reason="effect_observed", evidence=evidence, event=event)
        return [key]

    def nav_transition(self, s: str, a: str, t: str, prediction: dict, event: Optional[str] = None) -> List[str]:
        if not self.enabled:
            return []
        err = int(prediction.get("next") != t)
        eid = self.mem.store(OWNER, "episodic", "transition",
                             {"s": s, "a": a, "t": t, "pred": prediction.get("next"), "pred_src": prediction.get("source"),
                              "pred_p": prediction.get("p"), "error": err},
                             source="observation", provenance=[event or f"tick:{self.k.meta['tick']}"],
                             reason="experience", event=event)
        events = [eid]
        key = f"T|{s}|{a}"
        rec = self.k.store.get("semantic", key)
        first = rec is None
        recovering = (rec is not None and "invalidated" in rec["relations"]
                      and "superseded_by" not in rec["relations"])
        if first:
            for r, pv in sorted(self.wm.rule_predictions(s, a).items()):
                events.append(self._rule_test(r, pv == t, eid, event))
            content = {"next": {t: 1}, "n": 1}
            if self.k.config["drift_streak_limit"] > 0:
                content.update(streak_t=t, streak_n=0)
            self.mem.store(OWNER, "semantic", "transition_belief", content, source="observation",
                           provenance=[eid], reason="belief_new", key=key, confidence=1.0, event=event)
            changed = True
        else:
            c = {"next": dict(rec["content"]["next"]), "n": rec["content"]["n"] + 1}
            old = argmax_next(rec["content"], s, self.k.config["slip_resilient_model"])
            c["next"][t] = c["next"].get(t, 0) + 1
            if recovering:
                # A real new observation replaces explicitly invalidated evidence.
                c = {"next": {t: 1}, "n": 1}
            limit = self.k.config["drift_streak_limit"]
            if limit > 0:
                c.update(streak_t=rec["content"].get("streak_t", old),
                         streak_n=rec["content"].get("streak_n", 0))
                if recovering:
                    c.update(streak_t=t, streak_n=0)
                if self.k.config["realtime_revision_checks"]:
                    if t == s:
                        pass  # A stationary slip never resets drift evidence.
                    elif t == old:
                        c["streak_n"] = 0
                    elif t != s:
                        c["streak_n"] = c["streak_n"] + 1 if c["streak_t"] == t else 1
                        c["streak_t"] = t
                    if t != s and t != old and c["streak_n"] >= limit:
                        c["next"], c["n"] = {t: c["streak_n"]}, c["streak_n"]
                        c["streak_n"] = 0
            new = argmax_next(c, s, self.k.config["slip_resilient_model"])
            changed = new != old
            revise_checks = self.k.config["realtime_revision_checks"] and changed and new != s
            if revise_checks:
                # Freeze hypotheses and dependencies BEFORE the revised fact is
                # written, preventing the tested edge from confirming itself.
                rule_predictions = self.wm.rule_predictions(s, a)
                use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
                affected = set()
                for skey in self.k.store.keys("procedural"):
                    skill = self.k.store.get("procedural", skey)
                    if skill["type"] != "route_skill" or not self.mem.valid(skill):
                        continue
                    route = self._skill_route(skey, skill, use_inferred=use_inf)
                    if route is not None and (s, a, old) in route:
                        affected.add(skey)
            self.mem.update(OWNER, "semantic", key, c, reason="revise:belief_revision" if changed else "count_update",
                            evidence=[eid], confidence=c["next"][new] / c["n"], event=event,
                            relations={k: v for k, v in rec["relations"].items() if k != "invalidated"}
                            if recovering else None,
                            change={"op": "count", "outcome": t, "argmax_changed": changed})
            if revise_checks:
                for r, pv in sorted(rule_predictions.items()):
                    events.append(self._rule_test(r, pv == new, eid, event))
                self.wm._refresh()
                use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
                for skey in self.k.store.keys("procedural"):
                    skill = self.k.store.get("procedural", skey)
                    if (skill["type"] == "route_skill" and self.mem.valid(skill)
                            and (skey in affected or self._skill_route(skey, skill, use_inf) is None)):
                        self.mem.invalidate(OWNER, "procedural", skey, reason="skill_edge_revised", evidence=[eid], event=event)
                        events.append(skey)
        events.append(key)
        if changed and t != s:
            self.wm._ver = None
            self.wm._refresh()
            for b in sorted(self.wm.labels):
                if self.wm.facts.get((t, b)) == s:
                    events.append(self._pair(a, b, eid, event))
                    if b != a:
                        events.append(self._pair(b, a, eid, event))
        if self.k.config["relational_skills"]:
            events.extend(self._record_effect(s, a, t, eid, event))
        return events

    def _skill_route(self, key, rec, use_inferred):
        """Strict full route, used for read-only revision dependency checks."""
        parts = key.split("|")
        if len(parts) == 3:
            _, node, goal = parts
        else:
            node, goal = rec["content"].get("start"), rec["content"].get("goal")
            if node is None or goal is None:
                return None
        seen, route = {node}, []
        for action in rec["content"].get("actions", []):
            target = self.wm.predict(node, action, use_inferred)["next"]
            if target is None or target in seen:
                return None
            route.append((node, action, target))
            seen.add(target)
            node = target
        return route if node == goal else None

    def _rule_test(self, rule: str, ok: bool, eid: str, event) -> str:
        key = f"R|{rule}"
        rec = self.k.store.get("semantic", key)
        c = dict(rec["content"]) if rec else {"conf": 0, "disc": 0, "n": 0}
        c["conf"] += int(ok)
        c["disc"] += int(not ok)
        c["n"] += 1
        conf = (1 + c["conf"]) / (2 + c["conf"] + c["disc"])
        if rec is None:
            self.mem.store(OWNER, "semantic", "rule_belief", c, source="prediction_test", provenance=[eid],
                           reason="rule_test", key=key, confidence=conf, event=event)
        else:
            self.mem.update(OWNER, "semantic", key, c, reason="rule_test", evidence=[eid], confidence=conf,
                            event=event, change={"op": "rule_test", "confirmed": ok})
        return key

    def _pair(self, a: str, b: str, eid: str, event) -> str:
        key = f"P|{a}|{b}"
        rec = self.k.store.get("semantic", key)
        if rec is None:
            self.mem.store(OWNER, "semantic", "inverse_pairing", {"count": 1}, source="round_trip",
                           provenance=[eid], reason="pairing_new", key=key, event=event)
        else:
            self.mem.update(OWNER, "semantic", key, {"count": rec["content"]["count"] + 1}, reason="pairing_update",
                            evidence=[eid], event=event)
        return key

    @staticmethod
    def _sanitize_route(start: str, actions: List[str], transitions: Optional[List[list]]) -> List[str]:
        """Bug 1 fix: strip stationary self-loops (slip, t == s) and cycles from a route before it is
        stored as a procedural skill. Uses the observed (s, a, t) transitions, not the raw action string,
        so a slip-contaminated episode stores only the clean node-to-node route. If transitions are
        unavailable, falls back to the raw actions (legacy callers / direct unit calls)."""
        if not transitions:
            return list(actions)
        # Keep only moves that actually changed the node, in order.
        moves = [(s, a) for s, a, t in transitions if t != s]
        # Remove cycles: if we revisit a node, drop everything back to its first occurrence.
        node_of = {}
        clean: List[tuple] = []
        pos = start
        for s, a in moves:
            if s in node_of:
                clean = clean[:node_of[s]]
                node_of = {x: i for i, (x, _) in enumerate(clean)}
            node_of[s] = len(clean)
            clean.append((s, a))
        return [a for _, a in clean]

    @staticmethod
    def _relational_outcome_reliability(record, content):
        """Apply only the new outcome's delta whenever a prior is non-Bayesian."""
        ratio = (content["succ"] + 1) / (content["n"] + 2)
        if record is None or not record["content"].get("consolidated", False):
            return ratio
        previous_ratio = (record["content"]["succ"] + 1) / (record["content"]["n"] + 2)
        previous = record["reliability"]
        if previous == previous_ratio:
            return ratio
        return max(0.0, min(1.0, previous + ratio - previous_ratio))

    def nav_episode(self, start: str, goal: str, success: bool, actions: List[str], used_skill: bool,
                    evidence: List[str], event: Optional[str] = None, transitions: Optional[List[list]] = None,
                    source: str = "own_episode", retrieved: Optional[str] = None,
                    route_deviated: bool = False, route_complete: bool = True) -> List[str]:
        """Procedural update: a successful route becomes/refreshes a skill; a failed skill loses reliability.
        Stored/updated actions are slip- and cycle-sanitized via observed transitions.
        Composed execution learns the full start/goal route through the same path.
        Constituent reliability is unchanged: an episode-level failure cannot
        identify which constituent failed. Successful composition learns the
        full route; exact direct execution alone credits an existing skill failure.
        """
        if not self.enabled or not evidence:
            return []
        keys = retrieved.split("+") if isinstance(retrieved, str) else []
        records = [self.k.store.get("procedural", key) for key in keys]
        relational = (any(key.startswith("R_SKILL|") for key in keys)
                      or any(isinstance(rec, dict) and rec.get("type") == "relational_skill" for rec in records))
        composed_relational = relational and "+" in retrieved
        valid_relational = False
        if relational:
            from xaip.action.controller import _valid_evidence_record
            from xaip.language.interface import _valid_schema
            # Outcome evidence remains valid below the route-reuse threshold;
            # demotion must not erase subsequent empirical history.
            valid_relational = bool(keys) and all(
                _valid_evidence_record(self, rec, "relational_skill", "procedural")
                and self.mem.valid(rec) and _valid_schema(rec)
                and type(rec.get("reliability")) in (int, float)
                and 0 <= rec["reliability"] <= 1 and math.isfinite(rec["reliability"])
                for rec in records)
        if (relational and not composed_relational and self.k.config["relational_skills"] and not route_deviated
                and route_complete and actions and valid_relational):
            from xaip.language.interface import _valid_schema
            rec = self.k.store.get("procedural", retrieved)
            if _valid_schema(rec) and rec["id"] == retrieved:
                content = dict(rec["content"])
                content["succ"] += int(success)
                content["n"] += 1
                reliability = self._relational_outcome_reliability(rec, content)
                self.mem.update(OWNER, "procedural", retrieved, content, reason="relational_transfer",
                                evidence=evidence[-8:], event=event, reliability=reliability)
        if (success and self.k.config["relational_skills"]
                and (not relational or composed_relational and valid_relational and not route_deviated and route_complete)):
            self._relational_episode(start, goal, actions, transitions, evidence, source, event)
        skill_actions = self._sanitize_route(start, actions, transitions)
        if success and not skill_actions and start != goal:
            # A "successful" episode that produced no node-to-node route carries no reusable skill.
            return []
        key = f"S|{start}|{goal}"
        rec = self.k.store.get("procedural", key)
        seen = set()
        while (self.k.config["realtime_revision_checks"] and rec is not None
               and "superseded_by" in rec["relations"] and key not in seen):
            seen.add(key)
            key = rec["relations"]["superseded_by"]
            rec = self.k.store.get("procedural", key)
        if (success and rec is not None and not self.mem.valid(rec)
                and self.k.config["realtime_revision_checks"]):
            replacement = self.mem.supersede(OWNER, "procedural", key,
                {"actions": skill_actions, "succ": 1, "n": 1, "start": start, "goal": goal},
                source=source, provenance=evidence[-8:], reason="skill_recovered", event=event)
            fresh = self.k.store.get("procedural", replacement)
            self.mem.update(OWNER, "procedural", replacement, fresh["content"], reason="skill_recovery_reliability",
                            evidence=evidence[-8:], reliability=2 / 3, event=event)
            return [replacement]
        if rec is None:
            if not success:
                return []
            self.mem.store(OWNER, "procedural", "route_skill", {"actions": skill_actions, "succ": 1, "n": 1},
                           source=source, provenance=evidence[-8:], reason="skill_new", key=key,
                           reliability=2 / 3, event=event)
            return [key]
        c = dict(rec["content"])
        if not (used_skill or success):
            return []
        c["succ"] += int(success)
        c["n"] += 1
        if success and not used_skill:
            c["actions"] = skill_actions
        rel = (c["succ"] + 1) / (c["n"] + 2)
        self.mem.update(OWNER, "procedural", key, c, reason="skill_update", evidence=evidence[-8:], reliability=rel,
                        event=event)
        if rel < 0.34 and "invalidated" not in self.k.store.get("procedural", key)["relations"]:
            self.mem.invalidate(OWNER, "procedural", key, reason="skill_unreliable", evidence=evidence[-8:])
        return [key]

    def _relational_episode(self, start, goal, actions, transitions, evidence, source, event):
        """Compile only a continuous, fully observed route; erase loops once."""
        if not transitions or [x[1] for x in transitions] != actions:
            return
        node, route, nodes = start, [], [start]
        for s, action, t in transitions:
            if s != node:
                return
            node = t
            if t == s:
                continue
            if t in nodes:
                index = nodes.index(t)
                route, nodes = route[:index], nodes[:index + 1]
            else:
                route.append((s, action, t))
                nodes.append(t)
        if node != goal or not route:
            return
        before, after = self.wm.state_predicates(start), self.wm.state_predicates(goal)
        signature = goal_signature(before, after)
        if signature is None:
            return
        chain, attribution = [], list(evidence)
        for s, action, t in route:
            ps, pt = self.wm.state_predicates(s), self.wm.state_predicates(t)
            delta = predicate_delta(ps, pt)
            if not delta or set(ps) != set(before):
                return
            effect_key = "F|" + sha(canon(delta))
            effect = self.k.store.get("semantic", effect_key)
            if (effect is None or not any((e["s"], e["a"], e["t"]) == (s, action, t)
                    for e in effect["content"]["effects"])):
                return
            chain.append(delta)
            attribution.extend([effect_key, f"STATE_PRED|{s}", f"STATE_PRED|{t}", f"T|{s}|{action}"])
        key = "R_SKILL|" + signature
        rec = self.k.store.get("procedural", key)
        seen = set()
        while rec is not None and "superseded_by" in rec["relations"] and key not in seen:
            seen.add(key)
            key = rec["relations"]["superseded_by"]
            rec = self.k.store.get("procedural", key)
        c = {"delta_chain": chain, "domain": sorted(before),
             "desired": [[name, new] for name, _, new in predicate_delta(before, after)],
             "succ": rec["content"]["succ"] + 1 if rec else 1,
             "n": rec["content"]["n"] + 1 if rec else 1}
        if rec is not None and rec["content"].get("consolidated", False):
            c["consolidated"] = True
        recovered = rec is not None and not self.mem.valid(rec)
        if recovered:
            key = self.mem.supersede(OWNER, "procedural", key, c, source=source, provenance=attribution,
                                    reason="relational_recovered", event=event)
            rec = self.k.store.get("procedural", key)
        if rec is None:
            self.mem.store(OWNER, "procedural", "relational_skill", c, source=source, provenance=attribution,
                           reason="relational_new", key=key, reliability=2 / 3, event=event)
        else:
            reliability = ((c["succ"] + 1) / (c["n"] + 2) if recovered
                           else self._relational_outcome_reliability(rec, c))
            self.mem.update(OWNER, "procedural", key, c, reason="relational_update", evidence=attribution,
                            reliability=reliability, event=event)

    # ------------------------------------------------------------------ CONSOLIDATION
    def _consolidation_schemas(self):
        from xaip.language.interface import _relational_records
        return [record for record in _relational_records(self)
                if not isinstance(record.get("reliability"), bool)
                and isinstance(record.get("reliability"), (int, float))
                and 0.5 <= record["reliability"] <= 1.0]

    def _stale_skill_sweep(self):
        invalidated = []
        for key in self.k.store.keys("procedural", "S|"):
            parts = key.split("|")
            record = self.k.store.get("procedural", key)
            if (len(parts) != 3 or not isinstance(record, dict) or record.get("type") != "route_skill"
                    or not self.mem.valid(record)):
                continue
            actions = record["content"].get("actions")
            if not isinstance(actions, list) or any(not isinstance(action, str) or not action for action in actions):
                continue
            node, goal = parts[1], parts[2]
            seen, evidence = {node}, []
            stale = False
            for index, action in enumerate(actions):
                transition_key = f"T|{node}|{action}"
                transition = self.k.store.get("semantic", transition_key)
                if transition is None:
                    break  # Missing evidence is unknown, not a contradiction.
                evidence.append(transition_key)
                if not self.mem.valid(transition):
                    stale = True
                    break
                target = self.wm.predict(node, action)["next"]
                if (target is None or target == node or target in seen
                        or target == goal and index != len(actions) - 1):
                    stale = True
                    break
                node = target
                seen.add(node)
            else:
                stale = bool(evidence) and node != goal
            if stale and evidence:
                self.mem.invalidate(OWNER, "procedural", key, reason="consolidated_stale_skill",
                                    evidence=[key] + evidence[-8:])
                invalidated.append(key)
        return sorted(invalidated)

    @staticmethod
    def _macro_candidate(first, second):
        if first["content"]["domain"] != second["content"]["domain"]:
            return None
        chain = copy.deepcopy(first["content"]["delta_chain"] + second["content"]["delta_chain"])
        initial = {}
        for delta in chain:
            for name, old, _ in delta:
                initial.setdefault(name, old)
        simulated, changed = dict(initial), set()
        for delta in chain:
            if any(simulated[name] != old for name, old, _ in delta):
                return None
            for name, _, new in delta:
                if name in changed:  # A second Boolean flip is an intermediate reversal.
                    return None
                changed.add(name)
                simulated[name] = new
        desired = [[name, simulated[name]] for name in sorted(changed)
                   if simulated[name] != initial[name]]
        if not desired:
            return None
        signature = sha(canon(desired))
        content = {"delta_chain": chain,
                   "domain": sorted(set(first["content"]["domain"]) | set(second["content"]["domain"])),
                   "desired": desired, "succ": 1, "n": 1, "consolidated": True}
        return signature, content

    def _macro_has_observed_path(self, content):
        """Prefer an ordering supported by complete observed predicate paths."""
        chain, domain, desired = content["delta_chain"], set(content["domain"]), content["desired"]
        if not chain or len(chain) > 16:
            return False
        self.wm._refresh()
        for start in self.k.store.keys("semantic", "STATE_PRED|").__iter__():
            start = start.removeprefix("STATE_PRED|")
            before = self.wm.state_predicates(start)
            if before is None or set(before) != domain:
                continue
            failed = set()

            def search(index, node, seen):
                if index == len(chain):
                    after = self.wm.state_predicates(node)
                    delta = predicate_delta(before, after)
                    return bool(delta) and [[name, new] for name, _, new in delta] == desired
                marker = (index, node)
                if marker in failed:
                    return False
                for action in sorted(self.wm.labels):
                    transition = self.k.store.get("semantic", f"T|{node}|{action}")
                    if transition is None or not self.mem.valid(transition):
                        continue
                    target = self.wm.predict(node, action, False)["next"]
                    if target is None or target == node or target in seen:
                        continue
                    current, following = self.wm.state_predicates(node), self.wm.state_predicates(target)
                    if (current is None or following is None or set(current) != domain or set(following) != domain
                            or predicate_delta(current, following) != chain[index]):
                        continue
                    if search(index + 1, target, seen | {target}):
                        return True
                failed.add(marker)
                return False

            if search(0, start, {start}):
                return True
        return False

    def _compile_macro_schemas(self):
        from xaip.language.interface import _relational_records
        records = self._consolidation_schemas()
        # Demotion below the reuse threshold is not permission to erase a
        # canonical schema's outcome history by compiling it afresh.
        available = {sha(canon(record["content"]["desired"])) for record in _relational_records(self)}
        candidates = {}
        for first in records:
            for second in records:
                if first["id"] == second["id"]:
                    continue
                candidate = self._macro_candidate(first, second)
                if candidate is None:
                    continue
                signature, content = candidate
                if signature in available:
                    continue
                reliability = round(min(first["reliability"], second["reliability"]), 6)
                rank = (not self._macro_has_observed_path(content), len(content["delta_chain"]),
                        -reliability, first["id"], second["id"])
                if signature not in candidates or rank < candidates[signature][0]:
                    candidates[signature] = (rank, first["id"], second["id"], content, reliability)
        compiled = []
        for signature in sorted(candidates):
            _, first_id, second_id, content, reliability = candidates[signature]
            key = "R_SKILL|" + signature
            existing = self.k.store.get("procedural", key)
            if existing is None:
                self.mem.store(OWNER, "procedural", "relational_skill", content,
                    source="memory_consolidation", provenance=[first_id, second_id],
                    reason="consolidated_macro_schema", key=key, reliability=reliability)
            else:
                self.mem.update(OWNER, "procedural", key, content, reason="consolidated_macro_schema",
                                evidence=[first_id, second_id], reliability=reliability,
                                confidence=1.0, relations={})
            compiled.append(key)
        return compiled

    def consolidate(self):
        """Invalidate contradicted routes and fuse reliable relational schemas."""
        self.k.store.verify_integrity()
        invalidated, compiled = [], []
        if self.enabled:
            invalidated = self._stale_skill_sweep()
            if self.k.config["relational_skills"]:
                compiled = self._compile_macro_schemas()
        active_tools = [record["id"] for record in known_tools(self) if record["reliability"] >= 0.5]
        active_rskills = [record["id"] for record in self._consolidation_schemas()]
        summary = {"invalidated_skills": invalidated, "compiled_macro_schemas": compiled,
                   "active_tools": sorted(active_tools), "active_rskills": sorted(active_rskills),
                   "tick": self.k.clock}
        if self.enabled:
            evidence = sorted(set(invalidated + compiled)) or ["consolidation"]
            self.k.store.write("WORKSPACE", "working", "CONSOLIDATION|latest", summary,
                               "memory_consolidated", evidence)
        return copy.deepcopy(summary)

    # ------------------------------------------------------------------ MECH
    def mech_prior(self, problem, posterior, hyps, event):
        if not self.enabled:
            return []
        key = f"M|{problem}"
        content = {"hypotheses": hyps, "posterior": [round(p, 15) for p in posterior], "n": 0}
        rec = self.k.store.get("semantic", key)
        if rec is None:
            self.mem.store(OWNER, "semantic", "mech_posterior", content, source="diagnostic_prior",
                           provenance=[event], reason="prior_observed", key=key, confidence=max(posterior), event=event)
        else:
            self.mem.update(OWNER, "semantic", key, content, reason="prior_observed", evidence=[event],
                            confidence=max(posterior), event=event,
                            relations={k: v for k, v in rec["relations"].items()
                                       if k not in ("invalidated", "superseded_by")})
        return [key]

    def mech_experiment(self, problem: str, on: List[str], light: int, posterior: List[float], hyps: List[list],
                        event: Optional[str] = None) -> List[str]:
        if not self.enabled:
            return []
        eid = self.mem.store(OWNER, "episodic", "experiment", {"problem": problem, "on": sorted(on), "light": light},
                             source="observation", provenance=[event or f"tick:{self.k.meta['tick']}"],
                             reason="experience", event=event)
        key = f"M|{problem}"
        rec = self.k.store.get("semantic", key)
        old = rec.get("content") if rec else None
        count = old.get("n", 0) if isinstance(old, dict) else 0
        if type(count) is not int or count < 0:
            count = 0
        c = {"hypotheses": hyps, "posterior": [round(p, 15) for p in posterior], "n": count + 1}
        if rec is None:
            self.mem.store(OWNER, "semantic", "mech_posterior", c, source="bayes_update", provenance=[eid],
                           reason="posterior_new", key=key, confidence=max(posterior), event=event)
        else:
            self.mem.update(OWNER, "semantic", key, c, reason="posterior_update", evidence=[eid],
                            confidence=max(posterior), event=event)
        return [eid, key]
