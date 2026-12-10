"""Pure byte transformations for declarative, data-preserving file repairs."""
import csv
from collections.abc import Mapping
from contextlib import contextmanager
import io
import json
import math
from threading import RLock
import ast

from .python_sandbox import (safe_python_ast, py_syntax_valid, py_function_tests, function_name,
                             synthesize_function, validate_function_tests, py_call_function, values_equal,
                             python_tool_definition, synthesize_module_function, validate_python_concepts,
                             synthesize_module_pipeline, SynthesisError, _SynthesisBudget, _validate_candidate_count,
                             _pipeline_replace_body, _pipeline_synthesized_source)
from .python_sandbox import (callable_target_name, locate_function, _module_signature,
                             _module_ranked_concepts)
from xaip.kernel.kernel import _check_json
from xaip.language.writer import (doc_write_report, markdown_sections, markdown_source_matches,
                                  validate_document_options, validate_markdown_headers)

_CSV_LIMIT_LOCK = RLock()


def _checked_repair_bytes(original, source, function, tests, module_resolver=None, diagnostics=None):
    """Re-prove the preserved byte result before exposing a successful repair."""
    repaired = source.encode('utf-8-sig') if original.startswith(b'\xef\xbb\xbf') else source.encode('utf-8')
    if not py_function_tests(repaired, function, tests, module_resolver=module_resolver):
        if diagnostics is not None:
            for mistake in diagnostics.get('mistakes', []):
                mistake['resolved'] = False
        raise RuntimeError('preserved Python repair failed post-splice verification')
    return repaired


def py_synthesize_function(data, function, tests, param_names=None, max_candidates=80,
                           learned_concepts=None, diagnostics=None, module_resolver=None,
                           _synthesis_budget=None, _candidate_counter=None):
    """Synthesize a module function and splice only its definition into bytes."""
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise ValueError("diagnostics must be a dict")
    _validate_candidate_count(max_candidates, _synthesis_budget)
    synthesis = _SynthesisBudget() if _synthesis_budget is None else _synthesis_budget
    counter = [0] if _candidate_counter is None else _candidate_counter
    try:
        source = data.decode("utf-8-sig")
    except (UnicodeError, AttributeError) as exc:
        raise ValueError("invalid Python module") from exc
    tree = safe_python_ast(source, module_resolver=module_resolver)
    definitions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    definitions.update(getattr(tree, '_xaip_imported_helpers', {}))
    definitions.update(getattr(tree, '_xaip_imported_classes', {}))
    target = locate_function(tree, function)
    called = {node.func.id for node in ast.walk(target) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Name)} if target is not None else set()
    from xaip.directory_perception import infer_python_tests
    inline = infer_python_tests(source)
    documented_helpers = (set(inline) - {function}) & definitions
    for module, name, alias in getattr(tree, '_xaip_imports', []):
        sibling_source = module_resolver.get(module) if isinstance(module_resolver, Mapping) else module_resolver(module)
        sibling_tests = infer_python_tests(sibling_source)
        if name in sibling_tests or any(target.startswith(name + '.') for target in sibling_tests):
            documented_helpers.add(alias)
    if called & (definitions - {function}) or documented_helpers:
        try:
            coordinated = synthesize_module_pipeline(source, function, tests, param_names,
                                learned_concepts, max_candidates, module_resolver=module_resolver,
                                _synthesis_budget=synthesis, _candidate_counter=counter)
        except SynthesisError as exc:
            if counter[0] >= max_candidates or synthesis.exhausted:
                exc.diagnostics['candidates_tried'] = counter[0]
                if diagnostics is not None:
                    diagnostics.clear()
                    diagnostics.update(exc.diagnostics)
                raise
            coordinated = None
        if coordinated is not None:
            if diagnostics is not None:
                diagnostics.clear()
                diagnostics.update({key: value for key, value in coordinated.items()
                                    if key not in ('source', 'module_source')})
            updates = coordinated.get('module_updates', {})
            if isinstance(module_resolver, Mapping):
                resolver = dict(module_resolver, **updates)
            elif updates:
                resolver = lambda name: updates[name] if name in updates else module_resolver(name)
            else:
                resolver = module_resolver
            return _checked_repair_bytes(data, coordinated['module_source'], function, tests,
                                         module_resolver=resolver, diagnostics=diagnostics)
    try:
        result = synthesize_module_function(source, function, tests, param_names,
                                            learned_concepts, max_candidates - counter[0],
                                            module_resolver=module_resolver,
                                            _synthesis_budget=synthesis, _candidate_counter=counter)
    except SynthesisError as exc:
        exc.diagnostics['candidates_tried'] = counter[0]
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(exc.diagnostics)
        raise
    result['candidates_tried'] = counter[0]
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({key: value for key, value in result.items() if key not in ("source", "module_source")})
    if py_function_tests(data, function, tests, module_resolver=module_resolver):
        return data
    if isinstance(function, str) and '.' in function:
        return _checked_repair_bytes(data, result['module_source'], function, tests,
                                    module_resolver=module_resolver, diagnostics=diagnostics)
    repaired = _pipeline_synthesized_source(source, function, result)
    return _checked_repair_bytes(data, repaired, function, tests,
                                module_resolver=module_resolver, diagnostics=diagnostics)


def py_auto_repair(data, function, tests, max_candidates=64, diagnostics=None,
                   learned_concepts=None, param_names=None, module_resolver=None,
                   _synthesis_budget=None):
    """Synthesize from tests; preserve original bytes when no change is needed."""
    _validate_candidate_count(max_candidates, _synthesis_budget)
    concepts = validate_python_concepts(learned_concepts)
    synthesis = _SynthesisBudget() if _synthesis_budget is None else _synthesis_budget
    counter = [0]
    if isinstance(function, str) and '.' in function:
        return py_synthesize_function(data, function, tests, param_names, max_candidates,
                   concepts, diagnostics, module_resolver=module_resolver,
                   _synthesis_budget=synthesis, _candidate_counter=counter)
    if concepts:
        tree = safe_python_ast(data.decode('utf-8-sig'), module_resolver=module_resolver)
        target = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function), None)
        if target is not None and not py_function_tests(data, function, tests, module_resolver=module_resolver):
            # Learning only changes search order when a compatible fixed-signature
            # concept applies; retain legacy mutation support for other signatures.
            try:
                validate_function_tests(tests)
                _, params, examples = _module_signature(tree, function, tests, param_names)
                compatible, _ = _module_ranked_concepts(concepts, params, examples)
            except ValueError:
                compatible = []
            if compatible:
                return py_synthesize_function(data, function, tests, param_names, max_candidates,
                                              concepts, diagnostics, module_resolver=module_resolver,
                                              _synthesis_budget=synthesis, _candidate_counter=counter)
    if module_resolver is not None:
        try:
            source_text = data.decode('utf-8-sig')
        except (UnicodeError, AttributeError) as exc:
            raise ValueError("invalid Python module") from exc
        tree = safe_python_ast(source_text, module_resolver=module_resolver)
        if any(isinstance(node, ast.ImportFrom) for node in tree.body):
            return py_synthesize_function(data, function, tests, param_names, max_candidates,
                                           concepts, diagnostics, module_resolver=module_resolver,
                                           _synthesis_budget=synthesis, _candidate_counter=counter)
    options = {} if diagnostics is None else {"diagnostics": diagnostics}
    try:
        # Keep a deterministic share for composition when a large mutation
        # search fails. The caller's counter and resource budget remain shared.
        mutation_limit = max_candidates // 2 if max_candidates >= 64 else max_candidates
        source = synthesize_function(data, function, tests, mutation_limit, **options,
                                    _synthesis_budget=synthesis, _candidate_counter=counter)
        if source is None:
            return data
        repaired = _pipeline_replace_body(data.decode('utf-8-sig'), function, source)
        return _checked_repair_bytes(data, repaired, function, tests, diagnostics=diagnostics)
    except SynthesisError as exc:
        if counter[0] >= max_candidates or synthesis.exhausted:
            raise
        original_error = exc
    except ValueError as exc:
        # Only a missing function may bypass the legacy definition requirement.
        try:
            tree = safe_python_ast(data.decode("utf-8-sig"))
        except (ValueError, UnicodeError, AttributeError):
            raise exc
        if any(isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body):
            raise
        original_error = None
    try:
        return py_synthesize_function(data, function, tests, param_names, max_candidates,
                                      concepts, diagnostics, module_resolver=module_resolver,
                                      _synthesis_budget=synthesis, _candidate_counter=counter)
    except SynthesisError as exc:
        if original_error is not None:
            raise original_error
        raise ValueError(str(exc)) from exc


def json_key_path(key):
    """A string is a literal top-level key; a list is a nested path."""
    if key is None:
        return None
    keys = [key] if isinstance(key, str) else key
    if (not isinstance(keys, list) or not keys
            or any(not isinstance(part, str) or not part for part in keys)):
        raise ValueError("JSON key must be a nonempty string or a nonempty list of nonempty strings")
    return list(keys)


def read_json(data):
    """Decode a complete finite JSON document, including exponent overflow."""
    try:
        value = json.loads(data.decode("utf-8-sig"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        _check_json(value)
        return value
    except (UnicodeError, ValueError, TypeError, RecursionError, AttributeError) as exc:
        raise ValueError("invalid finite JSON document") from exc


def py_transform_json(py_data, function, input_data, output_data=b"", key=None, module_resolver=None):
    """Execute on private JSON data and return a finite root/nested document."""
    keys = json_key_path(key)
    if not py_syntax_valid(py_data, module_resolver=module_resolver):
        raise ValueError("unsafe or invalid Python module")
    value = read_json(input_data)
    result = py_call_function(py_data, function, [value], module_resolver=module_resolver)
    try:
        _check_json(result)
        if keys is not None:
            return json_set_nested(output_data, keys, result)
        return (json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("Python transformation must return finite JSON") from exc


def py_tool_transform_json(source, function, input_data, output_data=b"", key=None):
    """Invoke a registered fixed-signature tool using privately decoded JSON."""
    _, params = python_tool_definition(source, function)
    keys = json_key_path(key)
    value = read_json(input_data)
    if len(params) == 1:
        args = [value]
    elif isinstance(value, list) and len(value) == len(params):
        args = value
    elif isinstance(value, dict) and set(value) == set(params):
        args = [value[param] for param in params]
    else:
        raise ValueError("JSON input does not match tool parameters")
    result = py_call_function(source.encode("utf-8"), function, args)
    try:
        _check_json(result)
        if keys is not None:
            return json_set_nested(output_data, keys, result)
        return (json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("Python transformation must return finite JSON") from exc


def py_replace_function(data, function, source, module_resolver=None):
    """Replace top-level definitions while keeping all untouched source spans."""
    if not callable_target_name(function) or not isinstance(source, str):
        raise ValueError("invalid Python function replacement")
    replacement = safe_python_ast(source)
    if (len(replacement.body) != 1 or not isinstance(replacement.body[0], ast.FunctionDef)
            or replacement.body[0].name != function.split('.')[-1]):
        raise ValueError("source must be one safe definition of the requested function")
    if '.' in function:
        try:
            original = data.decode('utf-8-sig')
        except (UnicodeError, AttributeError) as exc:
            raise ValueError('invalid Python module for method replacement') from exc
        safe_python_ast(original, module_resolver=module_resolver)
        result = _pipeline_replace_body(original, function, source)
        safe_python_ast(result, module_resolver=module_resolver)
        bom = b'\xef\xbb\xbf' if data.startswith(b'\xef\xbb\xbf') else b''
        return bom + result.encode('utf-8')
    source = source.rstrip("\r\n") + "\n"
    try:
        original = data.decode("utf-8-sig")
        parsed = ast.parse(original)
    except (UnicodeError, SyntaxError, ValueError, RecursionError):
        original, parsed = "", None
    if parsed is None:
        result = source
    else:
        safe_python_ast(original, module_resolver=module_resolver)
        # AST line numbers use physical CR/LF lines, including inside comments;
        # str.splitlines would also split Unicode separators and form feeds.
        lines = io.StringIO(original, newline="").readlines()
        spans = []
        for node in parsed.body:
            if isinstance(node, ast.FunctionDef) and node.name == function:
                start = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list]) - 1
                spans.append((start, node.end_lineno))
        if spans:
            for start, end in reversed(spans):
                lines[start:end] = [source]
            result = "".join(lines)
        else:
            result = original + ("" if not original or original.endswith(("\r", "\n")) else "\n") + source
    safe_python_ast(result, module_resolver=module_resolver)
    bom = b"\xef\xbb\xbf" if data.startswith(b"\xef\xbb\xbf") else b""
    return bom + result.encode("utf-8")


@contextmanager
def csv_input(text):
    """Allow every field in this in-memory input; restore stdlib's global limit.

    The input length bounds a possible field length. Serialize our limit
    changes because the csv module's parser limit is process-wide.
    """
    with _CSV_LIMIT_LOCK:
        previous = csv.field_size_limit()
        try:
            csv.field_size_limit(max(previous, len(text)))
            yield io.StringIO(text, newline="")
        finally:
            csv.field_size_limit(previous)


def merge_defaults(data, defaults):
    """Shallowly fill missing/null defaults without replacing user values."""
    try:
        value = json.loads(data.decode("utf-8-sig"),
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        # JSON exponents can overflow Python floats without using NaN/Infinity
        # constants; validate the complete parsed object before preserving it.
        json.dumps(value, allow_nan=False)
        if not isinstance(value, dict):
            value = {}
    except (UnicodeError, ValueError):
        value = {}
    for key, default in defaults.items():
        if key not in value or value[key] is None:
            value[key] = default
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def clean_rows(data, columns, fill_value=None):
    """Retain valid CSV records; recover after a malformed physical line.

    A strict reader consumes complete quoted/multiline records. On a parse
    error only the first physical line of that record is discarded, allowing
    later valid records to be recovered even after an unmatched quote.
    Undecodable input propagates to the caller's normal action rollback.
    """
    with csv_input(data.decode("utf-8")) as source:
        return _clean_stream(source, columns, fill_value)


def json_set_nested(data, keys, value):
    """Set a nested leaf, preserving siblings and replacing nonobject parents."""
    if (not isinstance(keys, list) or not keys
            or any(not isinstance(key, str) or not key for key in keys)):
        raise ValueError("keys must be a nonempty list of nonempty strings")
    # Validate the supplied leaf even if input recovery will discard bad JSON.
    json.dumps(value, allow_nan=False)
    try:
        current = json.loads(merge_defaults(data, {}))
    except RecursionError:
        # Truncated/malformed nesting can exceed the stdlib parser depth before
        # it reaches the syntax error. The new operation treats this as invalid.
        current = {}
    parent = current
    for key in keys[:-1]:
        if not isinstance(parent.get(key), dict):
            parent[key] = {}
        parent = parent[key]
    parent[keys[-1]] = value
    return (json.dumps(current, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def csv_filter_rows(data, columns, column, allowed):
    """Apply the established CSV recovery rules, then keep exact cell matches."""
    if column not in columns:
        raise ValueError("filter column must occur in columns")
    if (not isinstance(allowed, list) or not allowed
            or any(not isinstance(cell, str) for cell in allowed)):
        raise ValueError("allowed must be a nonempty list of strings")
    cleaned = clean_rows(data, columns)
    index, accepted = columns.index(column), set(allowed)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    with csv_input(cleaned.decode("utf-8")) as stream:
        rows = csv.reader(stream, strict=True)
        writer.writerow(next(rows))
        writer.writerows(row for row in rows if row[index] in accepted)
    return output.getvalue().encode("utf-8")


def csv_metrics(data, column):
    """Aggregate finite cells from recoverable records under a valid header."""
    if not isinstance(column, str) or not column:
        raise ValueError("aggregation column must be a nonempty string")
    with csv_input(data.decode("utf-8-sig")) as source:
        try:
            header = next(csv.reader(source, strict=True))
        except (StopIteration, csv.Error) as exc:
            raise ValueError("CSV aggregation requires a valid header") from exc
        if column not in header:
            raise ValueError("aggregation column is absent from CSV header")
        source.seek(0)
        cleaned = _clean_stream(source, header, None)
    index, numbers = header.index(column), []
    with csv_input(cleaned.decode("utf-8")) as source:
        rows = csv.reader(source, strict=True)
        next(rows)
        for row in rows:
            try:
                value = float(row[index])
            except ValueError:
                continue
            if math.isfinite(value):
                numbers.append(value)
    if not numbers:
        raise ValueError("CSV aggregation requires finite numeric rows")
    try:
        total = math.fsum(numbers)
    except OverflowError as exc:
        raise ValueError("CSV aggregate overflow") from exc
    if not math.isfinite(total):
        raise ValueError("CSV aggregate must be finite")
    return {"count": len(numbers), "sum": round(total, 6), "min": round(min(numbers), 6),
            "max": round(max(numbers), 6), "mean": round(total / len(numbers), 6)}


def _clean_stream(source, columns, fill_value):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    header = True
    while True:
        position = source.tell()
        try:
            row = next(csv.reader(source, strict=True))
        except StopIteration:
            break
        except csv.Error:
            source.seek(position)
            source.readline()
            header = False
            continue
        if header:
            header = False
            continue
        if not any(cell.strip() for cell in row):
            continue
        if len(row) < len(columns) and fill_value is not None:
            row.extend([fill_value] * (len(columns) - len(row)))
        if len(row) == len(columns):
            writer.writerow(row)
    return output.getvalue().encode("utf-8")
