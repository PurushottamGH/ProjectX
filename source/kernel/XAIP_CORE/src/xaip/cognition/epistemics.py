"""Source evidence is a claim; finite execution is a scoped observation."""
from collections import defaultdict
import copy
import json
import re


def _normal(value):
    return re.sub(r'\s+', ' ', str(value)).strip().casefold()


def contradictions(documents, requested, *, identity=None, resolution=None, subjects=None):
    if identity is not None:
        from xaip.cognition.knowledge_identity import claim_groups
        groups = claim_groups(documents, identity)
        active = resolution[1] if resolution is not None else {}
        return [{'subject': subject, 'claims': [copy.deepcopy(claim) for claim, tokens in claims]}
                for subject, claims in sorted(groups.items()) if subject not in active
                and (subjects is None or subject in subjects)
                and len({json.dumps(claim['value'], sort_keys=True, ensure_ascii=True) for claim, tokens in claims}) >= 2
                and any(requested & tokens for claim, tokens in claims)]
    from xaip.cognition.knowledge_identity import claim_groups
    claims = claim_groups(documents)
    result = []
    for subject, values in sorted(claims.items()):
        distinct = {json.dumps(v['value'], sort_keys=True, ensure_ascii=True) for v, tokens in values}
        if (len(distinct) < 2 or subjects is not None and subject not in subjects
                or not any(requested & tokens for v, tokens in values)):
            continue
        result.append({'subject': subject, 'claims': [copy.deepcopy(item) for item, tokens in values]})
    return result


def result_status(matches, conflicts):
    if conflicts:
        return 'contested'
    statuses = {item['epistemic_status'] for item in matches}
    if not statuses:
        return 'unknown'
    return next(iter(statuses)) if len(statuses) == 1 else 'mixed_evidence'
