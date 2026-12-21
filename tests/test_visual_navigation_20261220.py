import numpy as np

from conceptgraph.navigation.visual_review import (
    AsyncReview,
    EvidenceStore,
    apply_review,
    decision,
    extra_select,
    parse_extra,
    visual_result,
)


def node(i, category="car", color="unknown", state="static"):
    return dict(
        node_id=str(i),
        original_index=i,
        category=category,
        center_world_m=[0, i * 2, 0],
        visual_color=color,
        visual_body="unknown",
        verified_motion_state=state,
    )


pose = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def ask(text="去那辆白车旁边。", action="接近"):
    return parse_extra(text, dict(动作=action, 目标="小汽车", 静止=False, 名次=1))


def evidence():
    return (
        dict(original="truck", votes={"truck": 3}, uid=11, evidence="a", history=["a"]),
        dict(key="a", time=1, scene="s", short=64, confidence=0.51),
        visual_result('{"object_tag":"car"}', "white", "sedan"),
    )


def test_correction_changes_selection_but_not_geometry():
    n = node(1, "truck")
    source = dict(
        nodes=[n], predictions=[dict(node_id="1", category="truck", center=[1, 3, 4], velocity_mps=0)]
    )
    corrected = apply_review(source, {"1": decision(*evidence())}, 1)
    assert extra_select(source["nodes"], ask("去汽车旁边"), 0, pose)["selected"] is None
    assert extra_select(corrected["nodes"], ask("去汽车旁边"), 1, pose)["selected"] == "1"
    assert corrected["predictions"][0]["category"] == "car" and n["category"] == "truck"
    assert (
        corrected["predictions"][0]["center"] == [1, 3, 4]
        and corrected["predictions"][0]["velocity_mps"] == 0
    )


def test_color_rank_unknown():
    ns = [node(1, color="black"), node(2, color="white"), node(3, color="white")]
    assert extra_select(ns, ask(), 1, pose)["selected"] == "1"
    assert extra_select(ns, ask(), 2, pose)["selected"] == "2"
    assert extra_select(ns, ask("找第二辆白车"), 2, pose)["selected"] == "3"
    assert extra_select([node(1)], ask(), 2, pose)["selected"] is None


def test_reference_color_and_direction():
    ns = [node(1, color="black"), node(2, color="white")]
    assert extra_select(ns, ask("去黑车前面的白车旁边"), 2, pose)["selected"] == "2"
    assert extra_select(ns, ask("去蓝车前面的白车旁边"), 2, pose)["selected"] is None


def test_motion_is_task_specific():
    ns = [node(1, color="white", state="dynamic")]
    assert extra_select(ns, ask("跟着白车", "跟车"), 2, pose)["selected"] == "1"
    assert extra_select(ns, ask("靠近停着的白车"), 2, pose)["selected"] is None


def test_wrong_track_and_deadline():
    b, o, r = evidence()
    s = EvidenceStore()
    assert not s.commit(("s", "1", 12), b, o, r, 2, 3)
    assert not s.commit(("s", "1", 11), b, o, r, 4, 3)
    assert not s.commit(("other", "1", 11), b, o, r, 2, 3)
    assert not s.commit(("s", "1", 11), dict(b, history=[]), o, r, 2, 3)
    assert s.commit(("s", "1", 11), b, o, r, 2, 3)["adopted"] == "car"


def test_past_measurement_must_still_be_bound():
    b, o, r = evidence()
    s = AsyncReview(None)
    key = ("s", "1", 11)
    s.completed[key, "a"] = (r, 2.0)
    try:
        assert not s.available([(key, b, o)], {"a": o}, 1)
        assert s.available([(key, b, o)], {"a": o}, 2)["1"]["usable_color"] == "white"
        assert not s.available([(key, dict(b, history=["b"]), o)], {"a": o}, 3)
    finally:
        s.close()


def test_protect_conflicting_and_weak_views():
    b, o, r = evidence()
    a = decision(b, o, r)
    d = decision(b, dict(o, key="b"), dict(r, color="black", suggestion="bus"), a)
    assert d["usable_color"] == "unknown" and d["adopted"] == "truck"
    assert decision(b, dict(o, short=22), r)["usable_color"] == "unknown"
    assert decision(b, dict(o, confidence=0.91), r)["adopted"] == "truck"


def test_ego_right_uses_camera_axis():
    ns = [node(1, color="black"), node(2, color="black")]
    ns[0]["center_world_m"][0] = -2
    ns[1]["center_world_m"][0] = 2
    assert extra_select(ns, ask("靠近右边那辆黑车。"), 2, pose)["selected"] == "2"


def test_online_navigator_consumes_pixels_and_stable_id():
    from conceptgraph.navigation.online import OnlineSemanticNavigator
    from conceptgraph.navigation.visual_review import OnlineReviewBridge
    from tests.navigation.test_online_state_machine import make_grid, navigation_cfg

    payload = dict(nodes=[], predictions=[])
    for i in (1, 2):
        n = node(i, "truck" if i == 2 else "car")
        n["measurement"] = {"state_uid": 10 + i}
        payload["nodes"].append(n)
        payload["predictions"].append(
            dict(
                node_id=str(i),
                category=n["category"],
                num_detections=5,
                depth_evidence=[],
                motion_state="static",
                center=[10 + 5 * i, 15, 0],
                extent=[2, 3, 1.5],
            )
        )
    with OnlineSemanticNavigator(
        navigation_cfg(),
        base_occupancy_grid=make_grid(shape=(36, 36)),
        online_config={"qwen_enabled": False},
    ) as nav:
        bridge = OnlineReviewBridge(nav)
        nav.set_query("到前面那辆灰色小汽车旁边去。")

        def update(i, r):
            return bridge.update("scene", i, [5, 15, 0, 1, 0], payload, r)

        assert update(0, {}).candidate_ids == []
        r = {
            str(j): dict(adopted="car", usable_color=c, usable_body="unknown", evidence=str(j))
            for j, c in [(1, "white"), (2, "gray")]
        }
        v = update(1, r)
        assert [bridge.sources[j] for j in v.candidate_ids] == [("scene", "2", 12)]
        payload["nodes"].reverse()
        payload["predictions"].reverse()
        assert update(2, r).candidate_ids == v.candidate_ids
