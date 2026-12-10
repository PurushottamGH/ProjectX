"""Stdlib operational workflow simulation and exact empirical telemetry replay.

The caller owns all environments. Replay restricts each observation to its
logged action: its outcomes are empirical experience, not autonomous-policy
success claims. Both interfaces emit the unchanged public Observation type.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import random
from collections.abc import Mapping
from pathlib import Path

from .xworld import Observation

__all__ = ["RealTimeWorkflowEnv", "ingest_transition_stream"]


def _name(value, field):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "|+\r\n"):
        raise ValueError(f"{field} must be a nonempty string without key delimiters")
    return value.strip()


def _rate(value, field):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"{field} must be a probability") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a probability")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be finite and in [0, 1]")
    return float(value)


def _record(row):
    if not isinstance(row, Mapping) or not all(k in row for k in ("s", "a", "t")):
        raise ValueError("transition records require s, a, t")
    out = {k: _name(row[k], k) for k in ("s", "a", "t")}
    goal = row.get("goal")
    out["goal"] = None if goal is None or goal == "" else _name(goal, "goal")
    for field in ("slip", "anomaly_rate"):
        if row.get(field) not in (None, ""):
            out[field] = _rate(row[field], field)
    return out


def _text_records(text):
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped:
        return
    if stripped.startswith("{"):
        for i, line in enumerate(stripped.splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL record at line {i}: {exc.msg}") from exc
                yield _record(row)
    else:
        reader = csv.DictReader(io.StringIO(stripped))
        if not reader.fieldnames or not {"s", "a", "t"} <= set(reader.fieldnames):
            raise ValueError("CSV header must contain s,a,t")
        for row in reader:
            yield _record(row)


def _records(source):
    if isinstance(source, os.PathLike):
        # Line iteration permits large/live empirical files without loading all
        # JSONL rows. CSV uses the same streaming reader.
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            first = next((line for line in stream if line.strip()), "")
            if first.lstrip().startswith("{"):
                for line in _chain_first(first, stream):
                    if line.strip():
                        yield _record(json.loads(line))
            elif first.strip():
                reader = csv.DictReader(_chain_first(first, stream))
                if not reader.fieldnames or not {"s", "a", "t"} <= set(reader.fieldnames):
                    raise ValueError("CSV header must contain s,a,t")
                for row in reader:
                    yield _record(row)
    elif isinstance(source, str):
        if "\n" not in source and "\r" not in source and not source.lstrip().startswith("{"):
            try:
                is_file = Path(source).is_file()
            except OSError:
                is_file = False
            if is_file:
                yield from _records(Path(source))
                return
        yield from _text_records(source)
    elif isinstance(source, Mapping):
        yield _record(source)
    else:
        for row in source:
            yield _record(row)


def _chain_first(first, stream):
    yield first
    yield from stream


def _transition_table(source):
    table, rates = {}, {}
    if isinstance(source, Mapping) and not {"s", "a", "t"} <= set(source):
        for key, value in source.items():
            if isinstance(key, tuple) and len(key) == 2:
                pairs = [(key[0], key[1], value)]
            else:
                if not isinstance(value, Mapping):
                    raise ValueError("transition tables map state -> action -> destination")
                pairs = [(key, action, destination) for action, destination in value.items()]
                table.setdefault(_name(key, "state"), {})
            for s, a, outcome in pairs:
                s, a = _name(s, "state"), _name(a, "action")
                if isinstance(outcome, str):
                    weights = {_name(outcome, "destination"): 1.0}
                elif isinstance(outcome, Mapping) and outcome:
                    weights = {}
                    for t, weight in outcome.items():
                        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                            raise ValueError("destination weights must be finite and positive")
                        weights[_name(t, "destination")] = float(weight)
                else:
                    raise ValueError("destination must be a state string or weighted state mapping")
                if not math.isfinite(sum(weights.values())):
                    raise ValueError("total destination weight must be finite")
                table.setdefault(s, {})[a] = weights
    else:
        for row in _records(source):
            s, a, t = row["s"], row["a"], row["t"]
            weights = table.setdefault(s, {}).setdefault(a, {})
            weights[t] = weights.get(t, 0.0) + 1.0
            edge_rates = {field: row[field] for field in ("slip", "anomaly_rate") if field in row}
            if (s, a) in rates and rates[s, a] != edge_rates:
                raise ValueError("duplicate transition records must agree on edge rates")
            rates[s, a] = edge_rates
    labels = sorted({a for actions in table.values() for a in actions})
    if not labels:
        raise ValueError("workflow needs at least one state/action transition")
    nodes = set(table) | {t for actions in table.values() for weights in actions.values() for t in weights}
    # Implicit terminal states retain a public nonempty action surface through
    # deterministic self-loops; these are never claimed as observed agent facts.
    for node in nodes:
        if not table.get(node):
            table[node] = {a: {node: 1.0} for a in labels}
    return {s: {a: dict(sorted(w.items())) for a, w in sorted(table[s].items())} for s in sorted(table)}, rates


class RealTimeWorkflowEnv:
    """Seeded workflow graph with live or scheduled atomic regime replacement.

    transitions: nested state/action table, (state, action)-key table, empirical
    records, CSV/JSONL text or path. Repeated records define outcome weights;
    record slip/anomaly_rate fields optionally override global probabilities.
    shift_at_step: {1-based action number: transitions}, or an action number
    together with new_transitions. A shift runs immediately before that action.
    reset changes position/goal, preserving live time, regime and RNG stream.
    """

    def __init__(self, transitions, *, seed=0, slip=0.0, anomaly_rate=0.0,
                 shift_at_step=None, new_transitions=None):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be int")
        self.slip, self.anomaly_rate = _rate(slip, "slip"), _rate(anomaly_rate, "anomaly_rate")
        self._table, self._edge_rates = _transition_table(transitions)
        self._nodes = tuple(self._table)
        self._rng = random.Random(seed)
        self.node, self.goal = self._nodes[0], None
        self.step_count, self.regime = 0, 0
        if isinstance(shift_at_step, int) and not isinstance(shift_at_step, bool):
            if new_transitions is None:
                raise ValueError("integer shift_at_step requires new_transitions")
            shift_at_step = {shift_at_step: new_transitions}
        if shift_at_step is not None and not isinstance(shift_at_step, Mapping):
            raise TypeError("shift_at_step must be a step mapping or integer")
        self._schedule = {}
        for step, source in (shift_at_step or {}).items():
            if isinstance(step, bool) or not isinstance(step, int) or step < 1:
                raise ValueError("scheduled action numbers must be positive integers")
            candidate = _transition_table(source)
            self._check_shift(candidate[0])
            self._schedule[step] = candidate

    def _check_shift(self, table):
        if set(table) != set(self._nodes):
            raise ValueError("regime shifts must preserve the established operational state set")

    def _obs(self):
        done = self.goal is not None and self.node == self.goal
        return Observation("nav", self.node, tuple(self._table[self.node]), self.goal, float(done), done)

    def reset(self, start=None, goal=None):
        start = self._nodes[0] if start is None else _name(start, "start")
        goal = None if goal is None else _name(goal, "goal")
        if start not in self._table or (goal is not None and goal not in self._table):
            raise ValueError("start and goal must be operational states")
        self.node, self.goal = start, goal
        return self._obs()

    def apply_regime_shift(self, new_transitions):
        table, rates = _transition_table(new_transitions)
        self._check_shift(table)
        self._table, self._edge_rates = table, rates
        self.regime += 1

    def step(self, action):
        scheduled = self._schedule.get(self.step_count + 1)
        table = scheduled[0] if scheduled else self._table
        if action not in table[self.node]:
            raise ValueError(f"action {action!r} unavailable at {self.node}")
        if scheduled:
            self._table, self._edge_rates = scheduled
            self.regime += 1
            del self._schedule[self.step_count + 1]
        weights = self._table[self.node][action]
        rates = self._edge_rates.get((self.node, action), {})
        self.step_count += 1
        if self._rng.random() >= rates.get("slip", self.slip):
            targets = list(weights)
            target = self._rng.choices(targets, weights=list(weights.values()), k=1)[0]
            if self._rng.random() < rates.get("anomaly_rate", self.anomaly_rate):
                alternatives = [n for n in self._nodes if n != target]
                if alternatives:
                    target = self._rng.choice(alternatives)
            self.node = target
        return self._obs()


class _ReplayWorld:
    """One empirical opportunity; no mutable agent policy or hidden overrides."""

    def __init__(self, record):
        self.record = record

    def reset(self):
        r = self.record
        return Observation("nav", r["s"], (r["a"],), r["goal"])

    def step(self, action):
        r = self.record
        if action != r["a"]:
            raise ValueError("agent action differs from empirical replay action")
        done = r["goal"] is not None and r["t"] == r["goal"]
        return Observation("nav", r["t"], (r["a"],), r["goal"], float(done), done)


def _rule_counts(agent):
    return {key[2:]: dict(rec["content"]) for key, rec in agent.k.store.data["semantic"].items() if key.startswith("R|")}


def ingest_transition_stream(agent, records, phase="realtime"):
    """Replay records through public lifecycle and return attributable diagnostics.

    Consecutive, continuous records sharing a goal form an episode. Reaching
    the goal learns its route; gaps, changed goals or stream end close failures.
    Controller abstentions are counted, while externally recorded experience
    is still learned without claiming that the controller executed that episode.
    Invalid later rows preserve already-ingested prefix experience and close
    any adapter-owned episode before propagating the error.
    """
    if agent._ep is not None or agent._state in ("stepped", "acted"):
        raise RuntimeError("stream ingestion requires an agent between episodes/actions")
    agent.set_phase(phase)
    before_rules = _rule_counts(agent)
    before_skills = {key: (rec["version"], agent.mem.valid(rec)) for key, rec in agent.k.store.data["procedural"].items()}
    report = {"phase": phase, "mode": "empirical_replay", "records": 0, "prediction_errors": 0,
              "belief_revisions": 0, "episodes": [], "decisions": [], "abstentions": 0, "already_at_goal": 0}
    previous_target = None
    blocked_goal = None
    try:
        for row in _records(records):
            if agent._ep is not None and (previous_target != row["s"] or agent._ep["goal"] != row["goal"]):
                report["episodes"].append(agent.end_episode(False))
            if previous_target != row["s"] or blocked_goal != row["goal"]:
                blocked_goal = None
            world = _ReplayWorld(row)
            agent.observe(world.reset())
            if row["goal"] is not None and row["s"] == row["goal"] and agent._ep is None:
                report["already_at_goal"] += 1
                blocked_goal = row["goal"]
            if (row["goal"] is not None and row["s"] != row["goal"]
                    and agent._ep is None and blocked_goal != row["goal"]):
                decision = agent.begin_episode(outcome_domain="empirical_nav")
                report["decisions"].append(dict(decision))
                if decision["decision"] == "ABSTAIN":
                    report["abstentions"] += 1
                    blocked_goal = row["goal"]
            old = agent.wm.predict(row["s"], row["a"], False)["next"]
            agent.step()
            outcome = world.step(agent.act())
            trace = agent.learn(outcome)
            new = agent.wm.predict(row["s"], row["a"], False)["next"]
            report["records"] += 1
            report["prediction_errors"] += trace["pred_error"]
            report["belief_revisions"] += int(old is not None and old != new)
            previous_target = row["t"]
            if agent._ep is not None and outcome.done:
                report["episodes"].append(agent.end_episode(True))
                blocked_goal = None
    finally:
        if agent._ep is not None:
            report["episodes"].append(agent.end_episode(False))
    after_rules = _rule_counts(agent)
    report["rules"] = {r: {"confirmed": c["conf"] - before_rules.get(r, {}).get("conf", 0),
                            "disconfirmed": c["disc"] - before_rules.get(r, {}).get("disc", 0),
                            "n": c["n"], "mean": (1 + c["conf"]) / (2 + c["conf"] + c["disc"])}
                       for r, c in sorted(after_rules.items())}
    report["rules_confirmed"] = sum(c["confirmed"] for c in report["rules"].values())
    report["rules_disconfirmed"] = sum(c["disconfirmed"] for c in report["rules"].values())
    skills = agent.k.store.data["procedural"]
    report["skills_learned"] = sorted(key for key in skills if key not in before_skills)
    report["skills_updated"] = sorted(key for key, rec in skills.items() if key in before_skills and rec["version"] != before_skills[key][0])
    report["skills_invalidated"] = sorted(key for key, rec in skills.items()
                                          if not agent.mem.valid(rec) and before_skills.get(key, (0, True))[1])
    report["prediction_error_rate"] = report["prediction_errors"] / report["records"] if report["records"] else 0.0
    report["state_hash"] = agent.k.state_hash()
    return report
