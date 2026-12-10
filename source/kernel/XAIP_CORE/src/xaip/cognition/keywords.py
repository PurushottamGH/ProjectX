"""Deterministic bounded ASCII intent tokens shared by learning and retrieval."""
import re

_WORDS = re.compile(r'[a-z]+[0-9]*')
_STOP = frozenset('a an the and or of to in on for from with is are be this that it as by '
                  'what how can do does please me my your you about tell'.split())


def keyword_tokens(text):
    if not isinstance(text, str):
        raise TypeError('keyword text must be a string')
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text[:100000]).lower()
    tokens = set()
    for word in _WORDS.findall(text):
        if word in _STOP or len(word) < 2:
            continue
        if len(word) > 5 and word.endswith('ies'):
            word = word[:-3] + 'y'
        elif len(word) > 5 and word.endswith('ing'):
            word = word[:-3]
        elif len(word) > 4 and word.endswith('ed'):
            word = word[:-2]
        elif len(word) > 3 and word.endswith('s') and not word.endswith(('ss', 'is', 'us')):
            word = word[:-1]
        tokens.add(word[:64])
    return sorted(tokens)[:128]


def valid_keywords(value):
    return (isinstance(value, list) and len(value) <= 128
            and all(isinstance(token, str) and re.fullmatch(r'[a-z][a-z0-9]{0,63}', token) for token in value)
            and value == sorted(set(value)))


def validate_intent(value):
    if value is not None and (not isinstance(value, str) or len(value) > 4096):
        raise ValueError('intent_hint must be text of at most 4096 characters or None')
    return keyword_tokens(value or '')
