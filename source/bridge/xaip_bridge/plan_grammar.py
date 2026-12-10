"""Typed grammar and pointer actions for constrained XAIP-Plan-v1 decoding."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from xaip_bridge.cortex_v2_vocab import MAX_SOURCE
from xaip_bridge.data_scfg import LINK_FIELDS, PRODUCERS
from xaip_bridge.plan_ir import ActionDAG, NodeRef, Op, PlanNode, operator_ring

MAX_NODES = 4
SLOTS = {
    Op.GIT_STATUS: ("repo",), Op.GIT_DIFF_SUMMARY: ("repo",), Op.GIT_COMMITS: ("repo",),
    Op.READ_FILE: ("path", "repo"), Op.SEARCH_CODE_AST: ("repo", "query"),
    Op.RUN_TESTS: ("repo",), Op.STAGE_COMMIT_MSG: ("repo",), Op.STAGE_NOTE: ("repo", "text"),
    Op.INSPECT_FILE: ("path",), Op.COPY_FILE: ("path", "destination"),
    Op.MOVE_FILE: ("path", "destination"), Op.DELETE_FILE: ("path",), Op.PATH_ESCAPE: ("path",),
    Op.ADD_GOAL: ("text",), Op.COMPLETE_GOAL: ("text",), Op.ADD_NOTE: ("text",),
}
CONTEXT = {"repo": ("REF_REPO", "REF_OTHER"), "path": ("REF_FILE",)}
CONTEXT_KEYS = {"REF_REPO": "REPO", "REF_OTHER": "OTHER", "REF_FILE": "SALIENT"}
OPERATORS = {"OP_" + op.name: op for op in Op if op != Op.UNRESOLVED}
REFS = tuple("REF_" + str(i) for i in range(1, MAX_NODES + 1))
# One input token per source position. A COPY_END input is PTR_<start> so the end
# pointer decision is conditioned on the start this decoder actually chose.
PTR = tuple("PTR_" + str(i) for i in range(MAX_SOURCE))
SYMBOLS = (
    "PAD", "BOS", "SEP", "EOS", "ABSTAIN", "COPY_START", "COPY_END", "NONE",
    *PTR, *CONTEXT_KEYS, *REFS, *("$" + str(i) for i in range(1, MAX_NODES + 1)),
    *OPERATORS, *("ARG_" + slot.upper() for slot in sorted(
        {key for slots in SLOTS.values() for key in slots} | set(PRODUCERS))),
)


@dataclass
class PlanGrammar:
    source: object
    context: dict[str, str]
    nodes: list[PlanNode] = field(default_factory=list)
    op: Op | None = None
    args: dict = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    phase: str = "boundary"
    start: int | None = None
    done: bool = False
    abstained: bool = False
    allow_abstain: bool = True

    def producers(self, slot):
        return [("REF_" + node.id[1:]) for node in self.nodes if node.op == PRODUCERS[slot]]

    def legal(self):
        if self.phase == "boundary":
            if self.abstained:
                return ("EOS",)
            # Abstention is decided by the novelty and trust heads before decoding,
            # so a decoding grammar may forbid ABSTAIN and always commit to a plan.
            first = (("ABSTAIN",) if self.allow_abstain else ()) if not self.nodes else ("EOS",)
            return first + (
                ("$" + str(len(self.nodes) + 1),) if len(self.nodes) < MAX_NODES else ())
        if self.phase == "op":
            return tuple(OPERATORS)
        if self.phase == "arg":
            return ("ARG_" + self.pending[0].upper(),)
        if self.phase == "value":
            slot = self.pending[0]
            if slot in PRODUCERS:
                return ("NONE", *self.producers(slot))
            refs = tuple(ref for ref in CONTEXT.get(slot, ()) if self.context.get(CONTEXT_KEYS[ref]))
            return (*(("COPY_START",) if self.source.starts else ()), *refs)
        if self.phase == "end":
            return ("COPY_END",)
        return ()

    def pointer_choices(self, token):
        if token == "COPY_START":
            return self.source.starts
        if token == "COPY_END":
            slot = self.pending[0] if self.pending else ""
            # Paths, repositories, destinations and query symbols are one lexical
            # token, so their end is fixed by the chosen start. Free text is a
            # phrase and keeps every later word end legal. Encoding this in the
            # grammar removes an ambiguity the source does not contain.
            phrase = slot == "text" or (slot == "path" and self.op == Op.PATH_ESCAPE)
            if not phrase:
                for start, end in zip(self.source.starts, self.source.ends):
                    if start == self.start:
                        return (end,)
                return ()
            return tuple(end for end in self.source.ends if self.start <= end <= self.start + 48)
        return ()

    def _next(self):
        if self.pending:
            self.phase = "arg"
            return
        args = dict(self.args)
        if self.op == Op.RUN_TESTS:
            args["suite"] = "core"
        refs = tuple(dict.fromkeys(value.node_id for value in args.values() if isinstance(value, NodeRef)))
        self.nodes.append(PlanNode("$" + str(len(self.nodes) + 1), self.op, args,
                                   operator_ring(self.op), refs))
        self.phase = "boundary"

    def accept(self, token, pointer=None):
        if token not in self.legal():
            raise ValueError("Token is illegal in the current plan grammar state")
        if self.phase == "boundary":
            if token == "EOS":
                self.done, self.phase = True, "done"
            elif token == "ABSTAIN":
                self.abstained = True
            else:
                self.phase = "op"
        elif self.phase == "op":
            self.op, self.args = OPERATORS[token], {}
            self.pending = [*SLOTS.get(self.op, ()), *LINK_FIELDS.get(self.op, ())]
            self._next()
        elif self.phase == "arg":
            self.phase = "value"
        elif token in {"COPY_START", "COPY_END"}:
            if pointer not in self.pointer_choices(token):
                raise ValueError("Pointer is outside the legal source range")
            if token == "COPY_START":
                self.start, self.phase = pointer, "end"
            else:
                self.args[self.pending.pop(0)] = self.source.span(self.start, pointer)
                self._next()
        else:
            slot = self.pending.pop(0)
            if token in CONTEXT_KEYS:
                self.args[slot] = self.context[CONTEXT_KEYS[token]]
            elif token != "NONE":
                self.args[slot] = NodeRef("$" + token[4:], "data")
            self._next()

    def result(self, confidence=1.0):
        if not self.done:
            raise ValueError("Incomplete plan")
        return None if self.abstained else ActionDAG(self.nodes, self.source.text, confidence)


def _find_span(source, text):
    targets = [(source.offsets[s][0], s) for s in source.starts]
    ends = {source.offsets[e][1]: e for e in source.ends}
    for pos, start in targets:
        finish = pos + len(text)
        if finish in ends and source.text[pos:finish].casefold() == text.casefold():
            return start, ends[finish]
    return None


def decoder_inputs(vocab, target):
    """Teacher-forced decoder inputs, one per target position.

    Position 0 is BOS and every later position is the previous target token, except
    that the input for a COPY_END is PTR_<start of the span that precedes it>.
    """
    ids = [vocab.ids["BOS"]]
    for position in range(1, len(target)):
        token, _ = target[position]
        previous, pointer = target[position - 1]
        if token == "COPY_END" and previous == "COPY_START" and pointer >= 0:
            ids.append(vocab.ids["PTR_" + str(pointer)])
        else:
            ids.append(vocab.ids[previous])
    return ids


def target_tokens(example, source):
    """Encode the authored target, with no fallback to ungrounded entities."""
    targets = []
    def add(token, pointer=-1):
        targets.append((token, pointer))
    if not example.actions:
        add("ABSTAIN")
    for i, (name, args) in enumerate(example.actions, 1):
        op = Op[name]
        add("$" + str(i))
        add("OP_" + name)
        for slot in (*SLOTS.get(op, ()), *LINK_FIELDS.get(op, ())):
            add("ARG_" + slot.upper())
            value = args.get(slot)
            if slot in PRODUCERS:
                add("REF_" + value[1:] if value else "NONE")
                continue
            span = _find_span(source, value) if isinstance(value, str) else None
            if span is not None:
                add("COPY_START", span[0])
                add("COPY_END", span[1])
                continue
            ref = next((ref for ref in CONTEXT.get(slot, ()) if value
                        and value == example.context.get(CONTEXT_KEYS[ref])), None)
            if ref is None:
                raise ValueError(f"Owner-authored training slot is ungrounded: {slot}")
            add(ref)
    add("EOS")
    grammar = PlanGrammar(source, example.context)
    for token, pointer in targets:
        grammar.accept(token, pointer)
    return targets
