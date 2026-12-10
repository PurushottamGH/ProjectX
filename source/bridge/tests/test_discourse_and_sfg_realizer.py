"""Realization fixtures treat structured execution as the only fact source."""
from dataclasses import replace

from xaip_bridge.discourse_planner import plan_response
from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.sfg_realizer import SFGRealizer, verify_bijection


def _steps(passed=319):
    return [
        StepResult("$1", Op.GIT_DIFF_SUMMARY, "R0", "ok",
                   {"repo": "ProjectX_Bridge", "dirty_count": 1, "branch": "master", "modified": ["sample.py"]}),
        StepResult("$2", Op.RUN_TESTS, "R1", "ok",
                   {"passed": passed, "failed": 0, "skipped": 0, "duration_s": 12.4, "verified": True}),
        StepResult("$3", Op.DIAGNOSE_FAILURES, "R0", "ok"),
        StepResult("$4", Op.STAGE_COMMIT_MSG, "R1", "ok", {"draft": "commit-review.json"}),
    ]


def test_four_step_realizer_aggregates_into_grounded_speech():
    response = plan_response(None, _steps())
    output = SFGRealizer().realize(response)
    assert output.voice_text == (
        "ProjectX_Bridge has changes, all 319 core tests passed in 12.4 seconds, "
        "and the commit message is staged."
    )
    assert "Changed file sample.py" in output.display_text
    assert "Draft commit-review.json" in output.display_text
    assert "$" not in output.voice_text and verify_bijection(response, output)


def test_bijection_rejects_hallucination_and_polarity_in_120_cases():
    lengths = []
    for i in range(120):
        response = plan_response(None, _steps(i + 400))
        output = SFGRealizer().realize(response)
        lengths.append(len(output.voice_text.split()))
        assert verify_bijection(response, output)
        if i % 4 == 0:
            forged = replace(output, voice_text=output.voice_text.replace(str(i + 400), "9999"))
        elif i % 4 == 1:
            forged = replace(output, voice_text=output.voice_text.replace("passed", "failed"))
        elif i % 4 == 2:
            forged = replace(output, display_text=output.display_text.replace("sample.py", "fake.py"))
        else:
            forged = replace(output, display_text=output.display_text.replace("ProjectX_Bridge", "AnotherRepo"))
        assert not verify_bijection(response, forged)
    assert sorted(lengths)[107] <= 30


def test_repeated_responses_vary_opening_and_surface_refusal():
    steps = _steps()[:1] + [StepResult("$2", Op.RUN_TESTS, "R3", "blocked",
        blocked_reason="ProjectX is permanently R0-locked and cannot be overridden.")]
    response = plan_response(None, steps)
    engine = SFGRealizer()
    results = [engine.realize(response) for _ in range(3)]
    assert len({tuple(item.voice_text.casefold().split()[:3]) for item in results}) == 3
    for output in results:
        assert "cannot be overridden" in output.voice_text and "confirmation" not in output.voice_text
        assert verify_bijection(response, output)
