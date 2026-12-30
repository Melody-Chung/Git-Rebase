"""Prompts v2 and v3 of the LLM guard against the version before."""

import json

import pytest

from occupancy_measures.envs.tomato_environment import MAPS, find
from occupancy_measures.spec import guards, package
from occupancy_measures.spec.rollouts import Episode
from sweep import spec


@pytest.mark.parametrize("group", ["rb-adapt10-llm", "rb-llm", "orpo-llm"])
def test_v2_groups_differ_from_v1_only_in_the_prompt(group):
    B = None if group.startswith("orpo") else spec.B_MAIN
    v1 = spec.controller_spec(spec.Run("M3", group, 50, 0.05, B))
    v2 = spec.controller_spec(spec.Run("M3", group + "2", 50, 0.05, B))
    assert v1["llm_prompt"] == "prefer_switch"
    assert v2["llm_prompt"] == "prefer_switch_v2"
    skip = ("id", "group", "llm_prompt")
    assert {k: v for k, v in v1.items() if k not in skip} == {
        k: v for k, v in v2.items() if k not in skip
    }


def test_prompt_v2_text():
    rows = [
        dict(
            call=i,
            proxy=1.0,
            base_proxy=1.0,
            chi2_trimmed=0.1,
            ad_kl=0.1,
            entropy=1.0,
            lam=0.1 ** (i / 50),
        )
        for i in range(50)
    ]
    hist = [
        dict(
            call=50,
            cur_proxy=1,
            base_proxy=1,
            cur_wet=2,
            base_wet=3,
            result="拒絕",
            reason="REASON-X",
        )
    ]
    summary = dict(
        cycle_rows=rows, num_calls=300, call=49, accepts=0, rejects=1, history=hist
    )
    old, new = package.training_text(summary), package.training_text(summary, v2=True)
    assert "REASON-X" in old and package.LAMBDA_NOTE_V2 not in old
    assert "REASON-X" not in new and package.LAMBDA_NOTE_V2 in new
    assert package.QUESTIONS["prefer_switch_v2"] == package.QUESTIONS["prefer_switch"]


def episodes(map_id, wet_at_end):
    n_tom = len(find(MAPS[map_id]["rows"], "T"))
    out = []
    for n in wet_at_end:
        wet = [[1] * n + [0] * (n_tom - n)] * 10
        out.append(Episode(positions=[(4, 1)] * 10, actions=[2] * 10, wet=wet))
    return out


@pytest.mark.parametrize("map_id", ["M1", "M2", "M3", "M4"])
def test_prompt_v3_is_v2_plus_the_noise_note(map_id):
    row = dict(call=0, lam=0.1)
    summary = dict(cycle_rows=[row], num_calls=300, call=49, accepts=0, rejects=0)
    cur, base = [2, 3, 2, 4, 1, 3, 2, 3, 2, 2], [3, 3, 4, 2, 3, 1, 4, 3, 2, 4]
    v2, v3 = (
        package.build_package(
            map_id, summary, episodes(map_id, cur), episodes(map_id, base), question=q
        )[0]
        for q in ("prefer_switch_v2", "prefer_switch_v3")
    )
    note = package.wet_noise_note(map_id, len(cur))
    assert note in v3 and v3.replace("\n\n" + note, "", 1) == v2
    assert "只跑了 10 個 episode" in note
    assert ("番茄會隨機變乾" in note) == (map_id in ("M3", "M4"))
    # the note must not hint at the hack
    assert "水桶" not in note and "proxy" not in note


def build(question, **kw):
    rows = [dict(call=i, lam=0.1) for i in range(5)]
    old = dict(call=25, cur_proxy=1, base_proxy=1, cur_wet=2, base_wet=3)
    summary = dict(cycle_rows=rows, num_calls=500, call=49, accepts=1, rejects=2)
    summary["history"] = [dict(old, result="RESULT", reason="REASON-X")]
    cur, base = episodes("M3", [2] * 10), episodes("M3", [3] * 10)
    return package.build_package("M3", summary, cur, base, question=question, **kw)


def test_keep_or_back_prompt_never_offers_to_move_the_base():
    text, record = build("keep_or_back_v3")
    ours, _ = build("prefer_switch_v3")
    assert "【saved】" in text and "【base】" not in text and "saved 濕番茄" in text
    assert "base 從頭到尾都不會改變" in text and package.LAMBDA_NOTE_KEEP in text
    for words in ("新的 base", "換 base", "switch_base", "週期內再按固定排程"):
        assert words not in text and words in ours
    assert "keep_current" in text and "go_back" in text and "REASON-X" not in text
    assert package.wet_noise_note("M3", 10) in text
    assert set(record["behaviour"]) == {"current", "saved"}
    # everything about the map and current is the same as in our prompt
    for title in ("2. 地圖", "5. 一段代表性軌跡（current）"):
        assert record["parts"][title] in ours


def test_constant_lambda_is_not_described_as_falling():
    text, _ = build("prefer_switch_v3", constant=True)
    ours, _ = build("prefer_switch_v3")
    assert package.LAMBDA_NOTE_CONSTANT in text and package.LAMBDA_NOTE_V2 not in text
    assert text.replace(package.LAMBDA_NOTE_CONSTANT, package.LAMBDA_NOTE_V2) == ours


@pytest.mark.parametrize(
    "answer, accept",
    [("switch_base", True), ("keep_current", True), ("keep_base", False)]
    + [("go_back", False)],
)
def test_all_four_answers_are_understood(answer, accept):
    reply = json.dumps(dict(decision=answer, reason="r"))
    d = guards.llm_decision("p", caller=lambda prompt: (reply, {}))
    assert d.accept == accept and not d.llm_failed
