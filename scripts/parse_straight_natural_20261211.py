"""Record Qwen3's inference for a driver command without a distance."""
import json

from conceptgraph.navigation.follow_language_qwen3 import FollowLanguageParser, MODEL_ID, MODEL_REVISION


COMMAND = '沿当前车道继续直行。'
PROMPT = ('将车载指令解析成 JSON，只含 action 和 distance_m。'
          '沿本车道直行的 action 是 keep_lane_forward。distance_m 只录入指令明确说的米数，未说则填 null。'
          '例：「这条车道一直往前开。」→{"action":"keep_lane_forward","distance_m":null}。'
          '只返回 JSON。待解析指令：')


if __name__ == '__main__':
    raw, = FollowLanguageParser()._generate([PROMPT+COMMAND])
    answer = json.loads(raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```'))
    assert answer == {'action':'keep_lane_forward','distance_m':None}
    print(json.dumps(dict(instruction=COMMAND,intent=answer,raw_model_output=raw,model_id=MODEL_ID,
                          model_revision=MODEL_REVISION),ensure_ascii=False,indent=2))
