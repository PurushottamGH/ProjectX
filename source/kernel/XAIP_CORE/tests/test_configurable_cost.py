"""Failure cost must affect decisions without changing historical defaults."""
import math
import pytest

from xaip import XAIP
from xaip.action import economics
from xaip.action.controller import decide_episode, expected_utility
from xaip.kernel.kernel import Kernel

def test_default_failure_cost_preserves_economics():
    assert Kernel(1).config['c_fail']==0.5
    assert expected_utility(0.8,20,5)==pytest.approx(0.63)
    assert economics.utility(False,True,10,3)==pytest.approx(-0.54)

def test_failure_cost_changes_expected_and_actual_utility():
    assert expected_utility(0.5,c_fail=2.0)==pytest.approx(-0.5)
    assert economics.utility(False,True,0,0,c_fail=2.0)==-2.0
    assert economics.utility(True,True,0,0,c_fail=2.0)==1.0

def test_controller_uses_each_agents_failure_cost():
    low=XAIP(4,{'c_fail':0.0})
    high=XAIP(4,{'c_fail':10.0})
    assert decide_episode(low,'n10000','n99999','adaptive')['decision']=='ATTEMPT'
    assert decide_episode(high,'n10000','n99999','adaptive')['decision']=='ABSTAIN'

@pytest.mark.parametrize('cost',[-1.0,float('nan'),float('inf'),True,'2'])
def test_invalid_failure_cost_rejected(cost):
    with pytest.raises((ValueError,TypeError)):
        Kernel(1,{'c_fail':cost})
    with pytest.raises((ValueError,TypeError)):
        expected_utility(0.5,c_fail=cost)
    with pytest.raises((ValueError,TypeError)):
        economics.utility(False,True,0,0,c_fail=cost)

def test_failure_cost_checkpoint_restoration(tmp_path):
    k=Kernel(8,{'c_fail':2.5})
    checkpoint=tmp_path/'checkpoint.json'
    k.checkpoint(checkpoint)
    restored=Kernel.from_checkpoint(checkpoint)
    assert restored.config['c_fail']==2.5
    assert restored.full_hash()==k.full_hash()

def test_legacy_checkpoint_without_failure_cost_restores_default(tmp_path):
    from xaip.kernel.kernel import canon,sha
    import json
    k=Kernel(8)
    checkpoint=tmp_path/'legacy.json'
    k.checkpoint(checkpoint)
    payload=json.loads(checkpoint.read_text())
    payload['config'].pop('c_fail')
    payload['config_sha256']=sha(canon(payload['config']))
    payload.pop('sha256')
    payload['sha256']=sha(canon(payload))
    checkpoint.write_text(canon(payload))
    restored=Kernel.from_checkpoint(checkpoint)
    assert restored.config['c_fail']==0.5
