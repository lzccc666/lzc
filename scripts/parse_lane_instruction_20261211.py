"""Generate the two frozen lane navigation intents with local Qwen3."""

import json

from conceptgraph.navigation.follow_language_qwen3 import FollowLanguageParser
from conceptgraph.navigation.lane_instruction_replay_20261211 import FORWARD, RIGHT, decode_answer, language_prompt

instructions = [FORWARD, RIGHT]
responses = FollowLanguageParser()._generate([language_prompt(i) for i in instructions])
print(json.dumps([dict(instruction=i, raw_model_output=r, intent=decode_answer(r))
                  for i, r in zip(instructions, responses, strict=True)], ensure_ascii=False, indent=2))
