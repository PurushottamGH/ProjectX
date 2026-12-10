"""Bridge checked directory functions to bounded structural synthesis."""
from __future__ import annotations

import ast
import copy


class PendingInquiry(ValueError):
    def __init__(self, pending):
        super().__init__('a distinguishing input requires a user answer')
        self.pending = pending


def synthesize(data, function, tests, learning, concepts, max_candidates, module_resolver=None):
    from xaip.environment import python_sandbox as ps
    from xaip.environment.learning_synthesis import synthesize as controlled
    from xaip.learning.search_prior import GrammarPrior
    from xaip.environment.file_repair import _checked_repair_bytes
    source = data.decode('utf-8-sig')
    tree = ps.safe_python_ast(source, module_resolver=module_resolver)
    target = ps.locate_function(tree, function)
    if (target is None or '.' in function or target.args.defaults or target.args.kwonlyargs
            or target.args.vararg or target.args.kwarg
            or any(set(case) - {'args', 'expected'} for case in tests)):
        return None
    if ps.py_function_tests(data, function, tests, module_resolver=module_resolver):
        return {'data': data, 'candidates_tried': 0, 'concept_ids': [], 'schema_ids': []}
    params = [argument.arg for argument in target.args.posonlyargs + target.args.args]
    if not 1 <= len(params) <= 4 or any(len(case.get('args', [])) != len(params) for case in tests):
        return None
    hint = ast.get_docstring(target) or function
    # Helper-dependent functions keep the established module pipeline search.
    helpers = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    helpers.update(getattr(tree, '_xaip_imported_helpers', {}))
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id in helpers for node in ast.walk(target)):
        return None
    from xaip.python_tools import infer_tool_type_sig, infer_concept_type_sig, _type_priority
    signature = infer_tool_type_sig(tests, params)
    schemas = [record for record in learning.get('schemas', [])
               if _type_priority(infer_concept_type_sig({'arity': record['content']['arity'],
                   'template': record['content']['support'][0]['template']}), signature) < 2]
    active = learning.get('active_inquiry', False)
    if not schemas and not active:
        return None
    result = controlled(function, tests, params, max_candidates, None, concepts, schemas,
                        GrammarPrior(learning['prior']) if learning.get('prior') is not None else None,
                        hint, 100000, None, learning.get('oracle'), active,
                        efficient_search=True, inquiry_focus=active, force_inquiry=active)
    ambiguity = result.get('ambiguity') or {}
    if active and ambiguity.get('inquiry') and len(ambiguity.get('survivors', [])) > 1:
        raise PendingInquiry({'schema': 'xaip-pending-inquiry-v1', 'status': 'pending',
            'tool_name': function, 'params': params, 'examples': copy.deepcopy(tests),
            'candidates': [{'source': item} for item in ambiguity['survivors']],
            'inquiry': copy.deepcopy(ambiguity['inquiry']), 'result': result})
    repaired = ps._pipeline_synthesized_source(source, function, result)
    result['data'] = _checked_repair_bytes(data, repaired, function, tests, module_resolver=module_resolver)
    result['strategy'] = 'schema_guided_workflow'
    return result
