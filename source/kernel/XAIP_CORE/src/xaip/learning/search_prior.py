"""Inspectable successful grammar counts with smoothing and exploration."""
import ast
from collections import Counter
import copy
import math

from xaip.kernel.kernel import canon, sha


def _literal_token(value):
    encoded = canon(value)
    if len(encoded) > 200:
        encoded = encoded[:128] + '|sha256:' + sha(encoded)
    return 'literal:' + type(value).__name__ + ':' + encoded


def _fragment_token(node):
    """Alpha-normalize variable names while retaining calls and literal evidence."""
    fragment, names = copy.deepcopy(node), {}
    call_names = {id(n.func) for n in ast.walk(fragment)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    for child in ast.walk(fragment):
        if isinstance(child, ast.Name) and id(child) not in call_names:
            child.id = names.setdefault(child.id, 'p' + str(len(names)))
    encoded = ast.unparse(fragment)
    if len(encoded) > 200:
        encoded = encoded[:128] + '|sha256:' + sha(encoded)
    return 'fragment:' + encoded


def grammar_tokens(source, schema_ids=()):
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError):
        return Counter()
    tokens = Counter()
    for node in ast.walk(tree):
        if isinstance(node, (ast.operator, ast.cmpop, ast.unaryop, ast.boolop)):
            tokens['operator:' + type(node).__name__] += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                tokens['method:' + node.func.attr] += 1
            elif isinstance(node.func, ast.Name):
                tokens['call:' + node.func.id] += 1
        elif isinstance(node, (ast.IfExp, ast.ListComp, ast.GeneratorExp)):
            tokens['structure:' + type(node).__name__] += 1
        elif isinstance(node, ast.Constant):
            tokens[_literal_token(node.value)] += 1
        if isinstance(node, ast.expr) and not isinstance(node, (ast.Name, ast.Constant)):
            size = sum(1 for _ in ast.walk(node))
            if 3 <= size <= 32:
                tokens[_fragment_token(node)] += 1
    tokens.update('schema:' + key for key in schema_ids)
    if not tokens:
        tokens['structure:atom'] = 1
    return tokens


def task_context(examples, params, hint):
    from xaip.python_tools import infer_tool_type_sig
    from xaip.cognition.keywords import keyword_tokens
    sig = infer_tool_type_sig(examples, params)
    return {'inputs': sig['inputs'], 'output': sig['output'], 'keywords': keyword_tokens(hint or '')}


class GrammarPrior:
    def __init__(self, counts=None):
        if not valid_counts(counts or {}):
            raise ValueError('invalid grammar prior counts')
        self.counts = copy.deepcopy(counts or {})

    @staticmethod
    def _keys(context):
        task = {key: context[key] for key in ('inputs', 'output', 'keywords') if key in context}
        return [canon(task), canon({'inputs': context['inputs'], 'output': context['output']}), '*']

    def observe(self, source, context, schema_ids=()):
        tokens = grammar_tokens(source, schema_ids)
        for key in self._keys(context):
            if key not in self.counts and len(self.counts) >= 512:
                continue
            row = self.counts.setdefault(key, {})
            for token, n in tokens.items():
                if token in row or len(row) < 512:
                    row[token] = min(2**31 - 1, row.get(token, 0) + n)

    def score(self, source, context, schema_ids=()):
        tokens = grammar_tokens(source, schema_ids)
        row = next((self.counts[k] for k in self._keys(context) if self.counts.get(k)), {})
        # Vocabulary includes unseen alternatives; a smoothed mixture has positive mass everywhere.
        denominator = sum(row.values()) + max(32, len(row) + len(tokens))
        logp = sum(n * math.log(0.9 * (row.get(t, 0) + 1) / denominator + 0.1 / max(32, len(row)))
                   for t, n in tokens.items()) / max(1, sum(tokens.values()))
        complexity = sum(1 for _ in ast.walk(ast.parse(source)))
        return logp - 0.015 * complexity

    def order_fillers(self, values, kind, context, budget=None):
        """Rank compatible options before product caps, keeping 25% floor exploration.

        Compatibility belongs to schema generation. This method never removes a
        supplied option or manufactures one, including in cold contexts.
        """
        pending = list(enumerate(values))
        preferred = context.get('preferred_values', [])
        row = next((self.counts[k] for k in self._keys(context) if self.counts.get(k)), {})
        if not row and not preferred:
            return [value for _, value in pending]
        scores = {}
        for index, value in pending:
            if kind in ('method', 'callable', 'operator'):
                token = ('call:' if kind == 'callable' else kind + ':') + value
                tokens, complexity = Counter({token: 1}), 1
            elif kind == 'expression':
                tokens = grammar_tokens(value)
                complexity = sum(1 for _ in ast.walk(ast.parse(value, mode='eval')))
            else:
                raise ValueError('unknown schema filler kind')
            if budget is not None:
                budget.charge(steps=complexity, units=len(value))
            denominator = sum(row.values()) + max(32, len(row) + len(tokens))
            scores[index] = ((sum(n * math.log(0.9 * (row.get(t, 0) + 1) / denominator
                                      + 0.1 / max(32, len(row))) for t, n in tokens.items())
                             / max(1, sum(tokens.values())) - 0.015 * complexity) if row else 0)
        ordered = []
        while pending:
            index = (0 if len(ordered) % 4 == 3 else
                     max(range(len(pending)), key=lambda i: (
                         pending[i][1] in preferred,
                         -preferred.index(pending[i][1]) if pending[i][1] in preferred else 0,
                         scores[pending[i][0]], -pending[i][0])))
            ordered.append(pending.pop(index)[1])
        return ordered

    def order(self, candidates, context, window=16, budget=None):
        pending, counter, exhausted = [], 0, False
        while pending or not exhausted:
            while len(pending) < window and not exhausted:
                try:
                    pending.append(next(candidates))
                except StopIteration:
                    exhausted = True
            if not pending:
                break
            if counter % 4 == 3:
                index = 0  # Original-order exploration guarantees eventual access.
            else:
                if budget is not None:
                    budget.charge(steps=len(pending), units=sum(len(p[0]) for p in pending))
                index = max(range(len(pending)), key=lambda i: (self.score(pending[i][0], context,
                          [k for k in pending[i][1] if k.startswith('SCHEMA|')]), -i))
            counter += 1
            yield pending.pop(index)


def load_prior(owner):
    record = owner.k.store.get('semantic', 'GRAMMAR_PRIOR|success')
    if record is None or not owner.mem.valid(record):
        return GrammarPrior()
    content = record.get('content')
    if (record.get('id') != 'GRAMMAR_PRIOR|success' or record.get('type') != 'grammar_prior'
            or record.get('source') != 'execution_examples' or not record.get('provenance')
            or not isinstance(content, dict)
            or set(content) != {'counts', 'smoothing', 'exploration_fraction', 'epistemic_status', 'verification_scope'}
            or content['smoothing'] != 1 or content['exploration_fraction'] != 0.25
            or content['epistemic_status'] != 'verified_execution' or content['verification_scope'] != 'finite_examples'
            or not valid_counts(content['counts'])):
        raise ValueError('invalid grammar prior record')
    return GrammarPrior(content['counts'])


def valid_counts(counts):
    import json
    from xaip.cognition.keywords import valid_keywords
    from xaip.python_tools import valid_type_sig
    if not isinstance(counts, dict) or len(counts) > 512:
        return False
    for key, row in counts.items():
        if not isinstance(key, str) or len(key) > 8192 or not isinstance(row, dict) or len(row) > 512:
            return False
        if key != '*':
            try:
                context = json.loads(key)
                if (not isinstance(context, dict) or set(context) not in ({'inputs', 'output'}, {'inputs', 'output', 'keywords'})
                        or not valid_type_sig({'arity': len(context['inputs']), 'inputs': context['inputs'], 'output': context['output']})
                        or 'keywords' in context and not valid_keywords(context['keywords']) or canon(context) != key):
                    return False
            except (ValueError, TypeError, KeyError):
                return False
        if any(not isinstance(token, str) or not 1 <= len(token) <= 256 or type(n) is not int or not 1 <= n <= 2**31 - 1
               for token, n in row.items()):
            return False
    return True


def record_success(owner, source, examples, params, hint, schema_ids=()):
    if not owner.k.config['learning_enabled'] or not owner.k.config['search_priors']:
        return
    context = task_context(examples, params, hint)
    prior = load_prior(owner)
    prior.observe(source, context, schema_ids)
    content = {'counts': prior.counts, 'smoothing': 1, 'exploration_fraction': 0.25,
               'epistemic_status': 'verified_execution', 'verification_scope': 'finite_examples'}
    key = 'GRAMMAR_PRIOR|success'
    if owner.k.store.get('semantic', key):
        owner.mem.update('LEARNING', 'semantic', key, content, reason='grammar_success', evidence=['execution_examples'])
    else:
        owner.mem.store('LEARNING', 'semantic', 'grammar_prior', content, source='execution_examples',
                        provenance=['execution_examples'], reason='grammar_success', key=key)
