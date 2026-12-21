import numpy as np
from conceptgraph.navigation.semantic import (
    parse_navigation_query,
    rank_candidate_targets,
)
from conceptgraph.navigation.task_motion import target_motion
from conceptgraph.navigation.visual_review import extra_select, parse_extra
from conceptgraph.navigation.types import SceneGraphNode


def test_no_implicit_motion_preference():
    nodes = {
        i: SceneGraphNode(
            i,
            "car",
            ["car"],
            "car",
            np.array([0.0, float(y), 0.0]),
            np.ones(3),
            motion_state=m,
            is_short_term=(m == "dynamic"),
        )
        for i, y, m in [(1, 10, "dynamic"), (2, 11, "static")]
    }

    def pick(text):
        parsed = parse_navigation_query(text, 8.0)
        return [
            r.node_id
            for r in rank_candidate_targets(
                parsed, nodes, [], np.zeros(2), 0.55, 0.30, 0.25
            )
        ]

    assert pick("靠近最近的小汽车") == [1, 2]
    assert pick("靠近停着的小汽车") == [2]
    assert pick("靠近正在行驶的小汽车") == [1]


def test_park_and_follow():
    assert target_motion("跟着本车道前面那辆黑车", "跟车") == "any"
    assert target_motion("停在那辆黑车旁边", "停车") == "static"
    assert target_motion("在行人附近靠边停一下", "停车") == "any"
    assert target_motion("开到前面那辆车旁边") == "any"
    assert target_motion("停进两辆车之间的空位") == "static"


def test_graph_state_and_color():
    pose = np.eye(4)
    pose[:2, 2] = [0, 1]
    nodes = [
        dict(
            node_id=str(i),
            original_index=i,
            category="car",
            center_world_m=[0, i + 5, 0],
            verified_motion_state=motion,
            visual_color="black",
            visual_body="unknown",
        )
        for i, motion in enumerate(["unknown", "dynamic", "static"])
    ]

    def choose(text, action):
        q = parse_extra(text, dict(动作=action, 目标="小汽车", 静止=True, 名次=1))
        return extra_select(nodes, q, 2, pose)["selected"]

    assert choose("靠近前面那辆黑车", "接近") == "0"
    assert choose("靠近前面行驶中的黑车", "接近") == "1"
    assert choose("停在前面那辆黑车旁边", "停车") == "2"
    assert choose("停在前面那辆红车旁边", "停车") is None
