"""The live and shadow routers share the same precedence."""
from tests.test_micro_cortex import FakeMicro
from xaip_bridge.routing_v2 import decide_intent


def test_loose_rule_cannot_steal_high_confidence_neural_label():
    micro = FakeMicro(label="REPO_DIFF")
    assert decide_intent("show me where this repo drifted", micro.predict).label == "REPO_DIFF"
    assert micro.calls == 1


def test_command_token_is_anchored():
    micro = FakeMicro(label="REFLECT")
    assert decide_intent("/reflect", micro.predict).label == "REFLECT"
    assert micro.calls == 0
    decide_intent("/reflecting", micro.predict)
    assert micro.calls == 1



def test_live_neural_precedence_skips_fuzzy_inspect(tmp_path, workspace):
    from xaip_bridge.blast_gate import BlastGate
    from xaip_bridge.live_chat import BridgeSession
    from xaip_bridge.local_retriever import LocalRetriever
    from xaip_bridge.native_memory import NativeMemory
    from xaip_bridge.native_mind import NativeMind
    from xaip_bridge.workspace_registry import WorkspaceRegistry

    memory = NativeMemory(tmp_path / "mind")
    registry = WorkspaceRegistry(memory.mind_dir, active_root=workspace)
    registry.add("BridgeLab", workspace)
    micro = FakeMicro(label="REPO_DIFF")
    gate = BlastGate(workspace, registry)
    session = BridgeSession(object(), workspace, memory=memory, micro=micro,
                            gate=gate, registry=registry)
    session.mind = NativeMind(memory, LocalRetriever(memory, workspace), workspace,
                              gate=gate, router=session.router, dispatch=session._dispatch,
                              registry=registry, micro=micro)
    result = session.handle("show me where BridgeLab drifted")
    assert result.intent != "inspect"
    assert result.backend == "native+micro_cortex"
    assert "BridgeLab" in result.reply
    assert micro.calls == 1

    memory.add_alias("bring me the paper ledger", "inspect sample.txt", "phrase")
    result = session.handle("bring me the paper ledger")
    assert result.executed and result.intent == "inspect"
    assert micro.calls == 1
