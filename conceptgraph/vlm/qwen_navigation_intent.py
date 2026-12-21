"""Parse Qwen text into bounded intents and select a target using graph evidence."""

import json
import math
import re

from conceptgraph.vlm.qnext_20261124 import WORDS, canonical
from conceptgraph.vlm.qnext_20261124_input_rule import is_reliable


RELATIONS = {'left_of', 'right_of', 'in_front_of', 'behind'}
CATEGORY_ALIASES = {'small_car': 'car', 'human': 'pedestrian', **{word: category for category, word in WORDS.items()}}


def read_response(raw):
    text = raw.strip()
    block = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
    try:
        value = json.loads(block[1] if block else text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def ranking_prompt(query):
    vocabulary = '、'.join(f'{word}={category}' for category, word in WORDS.items())
    return (
        '将车载选目标指令转换成一行JSON。你只读指令，不需要知道环境中是否存在目标。'
        'JSON恰有五项：targets（目标类别数组）、anchor（参照类别或null）、relation（方向或null）、'
        'rank（最近填1，第二近填2）、reliable（明确要求可靠证据、静止或授权条件填true，其他填false）。'
        '忽略否定句中被排除的对象要求，保留最终要选的距离名次。多个候选类别用数组表示。'
        '仅在有“以某物为参照”时填写anchor和relation，关系填写left_of、right_of、in_front_of、behind。'
        'targets是要选的对象类别，anchor是参照物类别。没有目标类别就填写空数组。类别词典：' + vocabulary + '。\n'
        '方向只能对应原句，左侧=left_of，右侧=right_of，前方=in_front_of，后方=behind。'
        '类别只能使用词典里的英文字段，小汽车用car，行人用pedestrian。\n'
        '找离我最近的摩托车 → {"targets":["motorcycle"],"anchor":null,"relation":null,"rank":1,"reliable":false}\n'
        '找公交车右边跟我距离最短的自行车 → {"targets":["bicycle"],"anchor":"bus","relation":"right_of","rank":1,"reliable":false}\n'
        '选离我第二近的摩托车，最近的跳过 → {"targets":["motorcycle"],"anchor":null,"relation":null,"rank":2,"reliable":false}\n'
        '信号可靠且目标停稳时才准许选离我最近的公交车 → '
        '{"targets":["bus"],"anchor":null,"relation":null,"rank":1,"reliable":true}\n'
        '找离我最近的自行车或公交车 → {"targets":["bicycle","bus"],"anchor":null,"relation":null,"rank":1,"reliable":false}\n'
        '待解析指令：' + query
    )


def read_ranking_intent(raw):
    value = read_response(raw)
    if value is None or set(value) != {'targets', 'anchor', 'relation', 'rank', 'reliable'}:
        return None
    targets, anchor, relation, rank, reliable = (value[k] for k in ('targets', 'anchor', 'relation', 'rank', 'reliable'))
    if not isinstance(targets, list) or any(not isinstance(target, str) for target in targets):
        return None
    targets = [CATEGORY_ALIASES.get(target, target) for target in targets]
    if any(target not in WORDS for target in targets):
        return None
    if isinstance(anchor, str):
        anchor = CATEGORY_ALIASES.get(anchor, anchor)
    value.update(targets=targets, anchor=anchor)
    if type(rank) is not int or rank not in (1, 2) or type(reliable) is not bool:
        return None
    if anchor is None and relation is None:
        return value
    if isinstance(anchor, str) and anchor in WORDS and isinstance(relation, str) and relation in RELATIONS:
        return value
    return None


def ground_ranking(intent, nodes, relations, *, require_evidence=False):
    """Use model-supplied semantic fields and current graph inputs only."""
    if intent is None:
        return None
    require_evidence = require_evidence or intent['reliable']
    allowed = [n for n in nodes if n['category'] in intent['targets'] and (not require_evidence or is_reliable(n))]
    if intent['anchor'] is not None:
        anchors = {n['node_id'] for n in nodes if n['category'] == intent['anchor']}
        witnesses = {e['source'] for e in relations if e['target'] in anchors and e['source'] != e['target']
                     and e['relation'] == intent['relation']}
        allowed = [n for n in allowed if n['node_id'] in witnesses]
    allowed.sort(key=lambda n: (n['distance_m'], n['node_id']))
    rank = intent['rank'] - 1
    selected = allowed[rank]['node_id'] if rank < len(allowed) else None
    ranking = ([selected] if selected is not None else []) + [n['node_id'] for n in nodes if n['node_id'] != selected]
    return canonical(dict(schema_version='1.0.0', selected_node_id=selected, ranking=ranking,
                          no_match=selected is None, explanation='Qwen intent applied to graph evidence', confidence=0.5))


def motion_prompt(query):
    return (
        '把乘员的车载导航指令转换成一行JSON，不查询环境。字段固定：'
        'action（靠边停车pull_over，驶入车位park_nearest，跟车follow_vehicle，其他unsupported），'
        'side（要求左侧left、右侧right，未说null），free（明确要求空闲、未占用为true），'
        'allowed（明确要求允许停车为true），color（说白车white、黑车black，否则null），'
        'speed（原句明确要求的速度上限，单位米每秒，否则null）。'
        'free和allowed未明确要求时填false，不补充额外要求。只输出JSON。\n'
        '到路边停一下 → {"action":"pull_over","side":null,"free":false,"allowed":false,"color":null,"speed":null}\n'
        '找个空着的车位停进去 → {"action":"park_nearest","side":null,"free":true,"allowed":false,"color":null,"speed":null}\n'
        '跟着本车道前面那辆黑车 → {"action":"follow_vehicle","side":null,"free":false,"allowed":false,"color":"black","speed":null}\n'
        '向左找允许停靠的路边位置，最多每秒3米 → '
        '{"action":"pull_over","side":"left","free":false,"allowed":true,"color":null,"speed":3}\n指令：' + query
    )


def expand_motion_intent(raw):
    value = read_response(raw)
    if value is None or set(value) != {'action', 'side', 'free', 'allowed', 'color', 'speed'}:
        return None
    action, side, free, allowed, color, speed = (value[k] for k in ('action', 'side', 'free', 'allowed', 'color', 'speed'))
    if action not in ('pull_over', 'park_nearest', 'follow_vehicle', 'unsupported') or side not in (None, 'left', 'right'):
        return None
    if type(free) is not bool or type(allowed) is not bool or color not in (None, 'white', 'black'):
        return None
    if speed is not None and (type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0):
        return None
    descriptions = {'pull_over': '路边停靠区域', 'park_nearest': '最近空闲车位', 'follow_vehicle': '本车道前车',
                    'unsupported': '未识别目标'}
    conditions = {}
    if action == 'follow_vehicle':
        conditions.update(category='vehicle', lane_relation='same_lane_ahead')
        if color is not None:
            conditions['color'] = color
    elif action in ('pull_over', 'park_nearest'):
        conditions['region_type'] = 'individual_parking_space' if action == 'park_nearest' else 'stopping_region'
        if free:
            conditions['free_occupancy_requirement'] = 'free'
        if allowed:
            conditions['parking_permission_requirement'] = 'allowed'
    constraints = {k: v for k, v in {'side': side, 'maximum_speed_mps': speed}.items() if v is not None}
    return canonical(dict(action=action, target_description=descriptions[action], requested_constraints=constraints,
                          needs_clarification=action == 'unsupported', target_conditions=[
                              dict(attribute=k, requested_value=v, grounding_required=True) for k, v in conditions.items()]))
