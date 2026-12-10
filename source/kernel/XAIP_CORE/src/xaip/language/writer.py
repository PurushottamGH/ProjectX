"""Deterministic Markdown composed from checked state and workspace snapshots.

The writer consumes a caller-supplied zone by protocol; it never opens host
paths. Byte repair callers may use the standalone report and seal helpers.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import html
import io
import json
import math
import re

from xaip.kernel.kernel import _check_json


_HEADINGS = {
    "summary": "Executive Summary", "state": "System State", "tools": "Tool Catalog",
    "skills": "Relational Skills", "consolidation": "Consolidation",
    "mistakes": "Mistakes and Lessons", "incidents": "Incidents", "tasks": "Tasks",
    "workflows": "Workflows", "workspace": "Workspace Summary", "action_plan": "Action Plan",
}
_DEFAULTS = {
    "executive_report": tuple(_HEADINGS),
    "incident_postmortem": ("summary", "state", "incidents", "mistakes", "tasks", "workflows", "action_plan"),
    "tool_catalog": ("state", "tools", "skills", "consolidation", "mistakes"),
    "workspace_summary": ("state", "workspace", "tasks", "workflows"),
    "action_plan": ("state", "mistakes", "incidents", "tasks", "workflows", "action_plan"),
}
_ALIASES = {heading.lower().replace(" ", "_"): key for key, heading in _HEADINGS.items()}
_ALIASES.update({"system_state": "state", "audit": "state", "workspace_files": "workspace",
                 "relational_skills": "skills", "lessons": "mistakes", "actions": "action_plan"})
_SEAL = re.compile(r"<!-- XAIP-GROUNDED-SHA256: ([0-9a-f]{64}) -->\n\Z")
_PROVENANCE = re.compile(r"^\[Provenance: (.+)\]$")
_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _text(value):
    """Render data as one inert Markdown line, including hostile identifiers."""
    text = " ".join(str(value).split())
    text = html.escape(text, quote=False)
    return text.translate({ord(character): "&#" + str(ord(character)) + ";"
                           for character in "\\`*_{}[]#|"})


def _citation(key):
    # Preserve exact identity whitespace; escape structure without normalizing data.
    text = html.escape(key, quote=False)
    characters = "\\`*_{}[]#," + "".join(chr(value) for value in range(32))
    return text.translate({ord(character): "&#" + str(ord(character)) + ";"
                           for character in characters})


def _provenance(evidence):
    return "[Provenance: " + ", ".join(_citation(key) for key in sorted(set(evidence))) + "]"


def document_slug(title):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("document title must be a nonempty string")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "document-" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:12]


def validate_document_options(doc_type, title, include_sections=None):
    """Validate options and return the ordered, canonical section names."""
    if not isinstance(doc_type, str) or doc_type not in _DEFAULTS:
        raise ValueError("unsupported document type")
    document_slug(title)
    if include_sections is None:
        return list(_DEFAULTS[doc_type])
    if not isinstance(include_sections, list) or not include_sections:
        raise ValueError("include_sections must be a nonempty list")
    selected = []
    for section in include_sections:
        if not isinstance(section, str):
            raise ValueError("document sections must be strings")
        name = section.strip().lower().replace(" ", "_")
        name = _ALIASES.get(name, name)
        if name not in _HEADINGS or name in selected:
            raise ValueError("unknown or duplicate document section")
        selected.append(name)
    return selected


def validate_markdown_headers(required_headers):
    """Normalize plain names or explicit first/second-level Markdown headers."""
    if not isinstance(required_headers, list) or not required_headers:
        raise ValueError("required_headers must be a nonempty list")
    result = []
    for header in required_headers:
        if (not isinstance(header, str) or not header.strip()
                or any(ord(char) < 32 for char in header)):
            raise ValueError("headers must be nonempty single-line strings")
        header = header.strip()
        match = re.fullmatch(r"(#{1,2}) +([^#].*)", header)
        if header.startswith("#") and match is None:
            raise ValueError("only first and second level headers are supported")
        item = (len(match[1]), match[2].strip()) if match else (None, header)
        if not item[1] or item in result:
            raise ValueError("headers must be nonempty and distinct")
        result.append(item)
    return result


def seal_document(body):
    """Append a seal hashing exactly the UTF-8 body preceding the footer."""
    if not isinstance(body, str) or "<!-- XAIP-GROUNDED-SHA256:" in body:
        raise ValueError("document body must be text without an existing seal")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return {"content": body + "<!-- XAIP-GROUNDED-SHA256: " + digest + " -->\n", "sha256": digest}


def _sections(data):
    if not isinstance(data, bytes):
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return None
    seal = _SEAL.search(text)
    if seal is None:
        return None
    body = text[:seal.start()]
    if "<!-- XAIP-GROUNDED-SHA256:" in body or hashlib.sha256(body.encode("utf-8")).hexdigest() != seal[1]:
        return None
    result, active, fence = [], None, None
    for line in body.splitlines():
        fenced = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fenced:
            token = fenced[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        heading = re.fullmatch(r"(#{1,2}) +(.+?) *", line)
        if heading:
            active = {"level": len(heading[1]), "title": html.unescape(heading[2]), "evidence": []}
            result.append(active)
        elif active is not None:
            provenance = _PROVENANCE.fullmatch(line)
            if provenance:
                identities = [item.strip() for item in provenance[1].split(", ")]
                if all(item and not any(char in item for char in "[]\r\n") for item in identities):
                    active["evidence"].extend(html.unescape(item) for item in identities)
    return result if fence is None else None


def markdown_sections(data, required_headers, require_provenance=True):
    """Check requested headings, per-section evidence, and the exact body seal."""
    headers = validate_markdown_headers(required_headers)
    if type(require_provenance) is not bool:
        raise TypeError("require_provenance must be bool")
    sections = _sections(data)
    if not sections:
        return False
    if require_provenance and any(not section["evidence"] for section in sections):
        return False
    return all(any((level is None or level == section["level"]) and title == section["title"]
                   for section in sections) for level, title in headers)


def markdown_source_matches(data, source_path, source_data):
    """Require the currently read source byte digest in a real provenance line."""
    sections = _sections(data)
    identity = "FILE|" + source_path + "|" + hashlib.sha256(source_data).hexdigest()
    return bool(sections) and any(identity in section["evidence"] for section in sections)


def _json(data):
    try:
        value = json.loads(data.decode("utf-8-sig"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        _check_json(value)
        return value
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError("source must contain a finite JSON document") from exc


def doc_write_report(source_json=None, *, title, doc_type="executive_report", source_path=None,
                     required_headers=None):
    """Return a sealed report using only request fields and source JSON bytes."""
    sections = validate_document_options(doc_type, title)
    headers = (validate_markdown_headers(required_headers) if required_headers is not None
               else [(2, _HEADINGS[name]) for name in sections])
    if source_json is not None and (not isinstance(source_json, bytes)
                                    or not isinstance(source_path, str) or not source_path):
        raise ValueError("source JSON bytes require a source path")
    request = {"title": title, "doc_type": doc_type, "required_headers": required_headers,
               "source_path": source_path}
    evidence = ["REQUEST|" + hashlib.sha256(_canonical(request).encode()).hexdigest()]
    if source_json is None:
        description = "No source JSON was supplied in this request."
    else:
        value = _json(source_json)
        evidence.append("FILE|" + source_path + "|" + hashlib.sha256(source_json).hexdigest())
        description = "Current source JSON values: " + _text(_canonical(value)) + "."
    chunks = ["# " + _text(title), "", "Document type: " + _text(doc_type) + ".",
              "", description, "", _provenance(evidence), ""]
    for level, heading in headers:
        if heading == title and level in (None, 1):
            continue
        chunks.extend(["#" * (level or 2) + " " + _text(heading), "", description,
                       "", _provenance(evidence), ""])
    return seal_document("\n".join(chunks) + "\n")["content"].encode("utf-8")


def _live_records(agent):
    from xaip.python_tools import valid_mistake_record, resolve_tool
    from xaip.language.interface import (_valid_envelope, _valid_tool_proof, _valid_schema,
        _diagnostic_content, _valid_consolidation_receipt, _valid_consolidation_references,
        _valid_task_receipt, _valid_workflow_receipt, _valid_task_references, _valid_workflow_references)

    records = {name: [] for name in ("tools", "skills", "consolidation", "mistakes", "incidents", "tasks", "workflows")}
    for namespace in ("procedural", "semantic", "working"):
        for key in agent.k.store.keys(namespace):
            rec = agent.k.store.get(namespace, key)
            valid, category = False, None
            try:
                if namespace == "procedural" and key.startswith("TOOL|"):
                    category = "tools"
                    resolved = resolve_tool(agent, rec['content'].get('name')) if isinstance(rec, dict) else None
                    valid = (_valid_envelope(rec, "python_tool") and rec["id"] == key
                             and resolved is not None and resolved['id'] == rec['id']
                             and _valid_tool_proof(rec))
                elif namespace == "procedural" and key.startswith("R_SKILL|"):
                    category = "skills"
                    valid = (_valid_envelope(rec, "relational_skill") and rec["id"] == key
                             and _valid_schema(rec) and rec["reliability"] >= 0.5)
                elif namespace == "semantic" and key.startswith("MISTAKE|"):
                    category = "mistakes"
                    valid = valid_mistake_record(rec) and rec["id"] == key
                elif namespace == "semantic" and key.startswith("M|"):
                    category = "incidents"
                    valid = (_valid_envelope(rec, "mech_posterior") and rec["id"] == key
                             and _diagnostic_content(rec) is not None)
                elif namespace == "working" and key.startswith("CONSOLIDATION|"):
                    category = "consolidation"
                    valid = _valid_consolidation_receipt(rec) and _valid_consolidation_references(agent, rec)
                elif namespace == "working" and key.startswith("TASK|"):
                    category = "tasks"
                    valid = _valid_task_receipt(rec, key[5:]) and _valid_task_references(agent, rec)
                elif namespace == "working" and key.startswith("WORKFLOW|"):
                    category = "workflows"
                    valid = _valid_workflow_receipt(rec, key[9:]) and _valid_workflow_references(agent, rec)
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
                valid = False
            if valid:
                records[category].append((key, rec))
    return records


def _file_summary(name, data):
    suffix = name.rsplit(".", 1)[-1].casefold()
    base = _text(name) + ": " + str(len(data)) + " bytes"
    try:
        if suffix == "json":
            return base + "; JSON values " + _text(_canonical(_json(data))) + "."
        if suffix == "csv":
            rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True))
            if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows[1:]):
                raise ValueError("invalid CSV shape")
            description = base + "; columns " + _text(_canonical(rows[0])) + "; data rows " + str(len(rows) - 1)
            for index, column in enumerate(rows[0]):
                numbers = []
                for row in rows[1:]:
                    try:
                        number = float(row[index])
                    except ValueError:
                        continue
                    if math.isfinite(number):
                        numbers.append(number)
                total = sum(numbers)
                if numbers and math.isfinite(total):
                    description += "; " + _text(column) + " numeric count " + str(len(numbers)) + ", sum " + str(total)
            return description + "."
        if suffix == "py":
            tree = ast.parse(data.decode("utf-8-sig"))
            names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            return base + "; Python syntax parses; top-level functions " + _text(_canonical(names)) + "."
    except (ValueError, TypeError, UnicodeError, SyntaxError, csv.Error, RecursionError):
        return base + "; content could not be validated as " + suffix.upper() + "."
    return base + "."


def compose_grounded_document(agent, doc_type, title, zone=None, include_sections=None):
    """Compose a read-only snapshot; every section cites its actual inputs."""
    selected = validate_document_options(doc_type, title, include_sections)
    agent.k.store.verify_integrity()
    state_hash, tick = agent.k.state_hash(), agent.k.meta["tick"]
    anchor = "STATE|" + state_hash
    records = _live_records(agent)
    files = {} if zone is None else zone._scan()[0]
    files = {name: data for name, data in sorted(files.items()) if name.casefold().endswith((".json", ".csv", ".py"))}
    file_ids = ["FILE|" + name + "|" + hashlib.sha256(data).hexdigest() for name, data in files.items()]
    evidence = {anchor}
    chunks = ["# " + _text(title), "", "Document type: " + _text(doc_type) + ".", "", _provenance([anchor]), ""]
    for section in selected:
        citations, lines = [anchor], []
        if section == "state":
            lines = ["Audited state hash: " + state_hash + ". Logical tick: " + str(tick)
                     + ". Audit records: " + str(agent.k.audit.n) + "."]
        elif section == "summary":
            lines = ["This snapshot contains " + ", ".join(str(len(values)) + " " + category
                     for category, values in records.items()) + ", and " + str(len(files)) + " checked workspace files."]
            citations += [key for values in records.values() for key, _ in values] + file_ids
        elif section == "workspace":
            lines = [_file_summary(name, data) for name, data in files.items()]
            citations += file_ids
            if not lines:
                lines = ["No checked JSON, CSV, or Python workspace files are available in this snapshot."]
        elif section == "action_plan":
            for key, rec in records["mistakes"]:
                if not rec["content"]["resolved"]:
                    lines.append("Review unresolved repair lesson " + _text(key) + ": "
                                 + _text(rec["content"]["failure_kind"]) + ".")
                    citations.append(key)
            for category in ("tasks", "workflows"):
                for key, rec in records[category]:
                    if not rec["success"]:
                        lines.append("Review the recorded unsuccessful " + category.rstrip("s") + " " + _text(key) + ".")
                        citations.append(key)
            if not lines:
                lines = ["No unresolved repair lessons or unsuccessful task/workflow receipts require follow-up in the validated records."]
                citations += [key for category in ("mistakes", "tasks", "workflows") for key, _ in records[category]]
        else:
            for key, rec in records[section]:
                content = rec.get("content", rec)
                lines.append(_text(key) + ": " + _text(_canonical(content)) + ".")
                citations.append(key)
            if not lines:
                lines = ["No valid " + _HEADINGS[section].lower() + " records are available in this audited snapshot."]
        evidence.update(citations)
        chunks.extend(["## " + _HEADINGS[section], ""])
        chunks.extend(line + "\n" for line in lines)
        chunks.extend([_provenance(citations), ""])
    result = seal_document("\n".join(chunks) + "\n")
    result["evidence"] = sorted(evidence)
    return result


def _safe_relative_path(path):
    if not isinstance(path, str) or not path:
        return False
    for part in path.split("/"):
        if (not part or part in (".", "..") or part.rstrip(" .") != part
                or any(ord(char) < 32 or char in '<>:"|?*\\' for char in part)
                or part.casefold() in {"xaip_core", "project_x", "archive"}
                or re.fullmatch(r"(?:con|prn|aux|nul|conin\$|conout\$|com[1-9¹²³]|lpt[1-9¹²³])", part.split(".")[0], re.I)):
            return False
    return True


def valid_document_receipt(receipt, name=None):
    """Validate stored metadata without claiming that an output file is current."""
    if not isinstance(receipt, dict) or set(receipt) != {"title", "doc_type", "sha256", "evidence", "output_path"}:
        return False
    try:
        validate_document_options(receipt["doc_type"], receipt["title"])
        if name is not None and document_slug(receipt["title"]) != name:
            return False
    except (ValueError, TypeError, UnicodeError):
        return False
    if not isinstance(receipt["sha256"], str) or _HASH.fullmatch(receipt["sha256"]) is None:
        return False
    evidence = receipt["evidence"]
    if (not isinstance(evidence, list) or not evidence or any(not isinstance(key, str) or not key for key in evidence)
            or len(set(evidence)) != len(evidence)):
        return False
    path = receipt["output_path"]
    if path is not None:
        if not _safe_relative_path(path) or not path.casefold().endswith(".md"):
            return False
    return True


def document_evidence_valid(agent, receipt):
    """Resolve receipt memory identities against current validated records."""
    if not valid_document_receipt(receipt):
        return False
    agent.k.store.verify_integrity()
    live = {key for values in _live_records(agent).values() for key, _ in values}
    for key in receipt["evidence"]:
        if key in live:
            continue
        if key.startswith("STATE|") and _HASH.fullmatch(key[6:]):
            continue
        if key.startswith("FILE|") and key.count("|") == 2 and _safe_relative_path(key[5:].rsplit("|", 1)[0]) \
                and _HASH.fullmatch(key.rsplit("|", 1)[1]):
            continue
        return False
    return True
