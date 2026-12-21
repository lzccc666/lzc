"""Parse the fixed three lane-navigation commands with Qwen3-1.7B."""
import json

from conceptgraph.navigation.follow_language_qwen3 import FollowLanguageParser

COMMANDS = ('沿当前车道往前开十二米。',
            '在前面的路口右转，驶入右转后的车道。',
            '在前面的路口左转，驶入左转后的车道。')
PROMPT = ('把中文车载指令转为一个JSON。仅含action和distance_m。'
          '留在当前车道前行输出keep_lane_forward，右转输出turn_right，左转输出turn_left。'
          'distance_m填写JSON数字（不可包含单位或中文数字），未说填null。'
          '例如“沿车道往前开八米”只返回 {"action":"keep_lane_forward","distance_m":8}，'
          '“前面右拐”只返回 {"action":"turn_right","distance_m":null}，'
          '“前面左拐”只返回 {"action":"turn_left","distance_m":null}。只给JSON。指令：')
answers=FollowLanguageParser()._generate([PROMPT+text for text in COMMANDS])
rows=[]
for text,raw in zip(COMMANDS,answers,strict=True):
    parsed=json.loads(raw.strip().removeprefix('```json').removesuffix('```'))
    assert set(parsed)=={'action','distance_m'} and parsed['action'] in {'keep_lane_forward','turn_left','turn_right'}
    assert parsed['distance_m'] is None or type(parsed['distance_m']) in (int,float)
    rows.append(dict(instruction=text,raw_model_output=raw,intent=parsed))
print(json.dumps(rows,ensure_ascii=False,indent=2))
