"""Text-only parsing of Chinese car-following requests into semantic slots."""

import json
import re
from pathlib import Path

from conceptgraph.navigation.semantic_tasks_20261123 import language_intent_schema


MODEL_ID = 'Qwen/Qwen3-1.7B'
MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
MODEL_PATH = Path(__file__).resolve().parents[2] / 'checkpoint' / 'Qwen3-1.7B'

ACTION = ('follow_vehicle', 'unsupported')
CATEGORY = ('vehicle', 'car', 'truck', 'bus', 'motorcycle', 'bicycle')
LANE = ('same_lane', 'left_lane', 'right_lane', 'other_lane')
DIRECTION = ('ahead', 'behind', 'left', 'right')
RANK = ('nearest',)


def follow_language_schema():
    base = language_intent_schema()['properties']
    properties = dict(
        action=base['action'] | {'enum': list(ACTION)},
        target_category={'enum': [None, *CATEGORY]},
        lane_relation={'enum': [None, *LANE]},
        direction={'enum': [None, *DIRECTION]},
        rank={'enum': [None, *RANK]},
    )
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def prompt(instruction):
    return (
        '只做中文车载跟车指令的语义提取。输出恰好一个 JSON 对象，只有以下五个字段，每个都要有。'
        '时间、限速、车距、颜色和细车型不在本字段表中，不要输出。\n'
        'action：跟随车辆是 follow_vehicle；停车、跟行人、取消跟车或其他任务是 unsupported，其他四字段全填 null。\n'
        'target_category：前车/车辆 vehicle，小汽车/轿车/SUV car，卡车/货车 truck，公交 bus，摩托 motorcycle，自行车 bicycle。未说明填 null。\n'
        'lane_relation：本车道/当前车道/同车道 same_lane，左侧车道 left_lane，右侧车道 right_lane，未指明左右的邻车道 other_lane。未说车道填 null。\n'
        'direction：前方/前车 ahead，后方 behind，侧方 left/right。若左或右只是车道的修饰词，方向另看目标的前后左右。未说填 null。\n'
        'rank：仅当原句明确说“最近、第一辆、最靠近”时填 nearest，其他都填 null。'
        '“前车”“前面的那辆车”“第二近”都不表示最近。\n'
        '沿当前车道跟随最近的前车。→{"action":"follow_vehicle","target_category":"vehicle","lane_relation":"same_lane","direction":"ahead","rank":"nearest"}\n'
        '跟着本车道前面的卡车。→{"action":"follow_vehicle","target_category":"truck","lane_relation":"same_lane","direction":"ahead","rank":null}\n'
        '跟着前车。→{"action":"follow_vehicle","target_category":"vehicle","lane_relation":null,"direction":"ahead","rank":null}\n'
        '到前方行人附近允许停靠的位置停车。→{"action":"unsupported","target_category":null,"lane_relation":null,"direction":null,"rank":null}\n'
        '待解析的乘员指令（JSON 字符串）：' + json.dumps(instruction, ensure_ascii=False)
    )


LEXICAL_CUES = {
    'lane_relation': {
        'same_lane': r'同车道|本车道|当前车道|自己(?:的)?车道|这条车道|我(?:们)?(?:现在)?所在(?:的)?车道|跟我们一条车道|和我们同一车道',
        'left_lane': r'左(?:边|侧)?(?:的)?车道',
        'right_lane': r'右(?:边|侧)?(?:的)?车道',
        'other_lane': r'隔壁(?:的)?车道|相邻(?:的)?车道|其他车道|旁边(?:的)?车道',
    },
    'direction': {'ahead': r'前方|前面的?|前边|前车|领头', 'behind': r'后方|后面的?|后边|后车',
                  'left': r'左(?:边|侧)(?!的?车道)', 'right': r'右(?:边|侧)(?!的?车道)'},
    'rank': {'nearest': r'(?<!第二)最近|第一辆|头一辆|最靠近'},
}
EXPLICIT_CATEGORY = {'truck':r'卡车|货车', 'bus':r'公交|巴士|大客车',
                     'car':r'小汽车|轿车|SUV|两厢车|面包车|越野车|皮卡',
                     'motorcycle':r'摩托', 'bicycle':r'自行车|单车'}
NON_FOLLOW = r'别(?:再)?跟|不要跟|不用(?:再)?跟|停止跟|取消跟|不再跟'
FOLLOW_CUE = r'跟(?:着|随|车|在|前车|紧|住|上)|随车'
UNSUPPORTED_SELECTION = r'第二近|第二辆|变道|并线|超车|掉头|车牌|白色|黑色|红色|蓝色|SUV|车距|间距|跟车距离'


def _expected_values(text, patterns):
    return {value for value, regex in patterns.items() if re.search(regex, text, re.I)}


def check_intent(instruction, intent):
    from jsonschema import Draft202012Validator

    errors = [f'格式：{err.message}' for err in Draft202012Validator(follow_language_schema()).iter_errors(intent)]
    if errors:
        return errors
    text = re.sub(r'\s+', '', instruction)
    vehicle_follow = bool(re.search(FOLLOW_CUE, text) and not re.search(NON_FOLLOW + r'|行人|徒步者', text))
    if intent['action'] == 'unsupported':
        if vehicle_follow:
            errors.append('原句明确跟随车辆')
        if any(value is not None for key, value in intent.items() if key != 'action'):
            errors.append('unsupported 的其它字段填 null')
        return errors
    if not vehicle_follow:
        errors.append('原句并非跟随车辆，action 填 unsupported')
    for slot, patterns in LEXICAL_CUES.items():
        obvious = _expected_values(text, patterns)
        if len(obvious) == 1 and intent[slot] not in obvious:
            errors.append(f'{slot}与原句不符，取 {next(iter(obvious))}')
        if not obvious and intent[slot] is not None:
            errors.append(f'{slot}未明说，填 null')
    categories = _expected_values(text, EXPLICIT_CATEGORY)
    if len(categories) == 1 and intent['target_category'] not in categories:
        errors.append(f'target_category应为 {next(iter(categories))}')
    elif not categories and intent['target_category'] not in {None, 'vehicle'}:
        errors.append('target_category 只允许普通 vehicle 或 null')
    return errors


def parse_model_answer(instruction, raw):
    raw = raw.strip()
    block = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', raw, re.DOTALL)
    try:
        slots = json.loads(block[1] if block else raw)
    except ValueError:
        return {'status': 'invalid_model_output', 'intent': None, 'errors': ['模型未返回 JSON 对象']}
    errors = check_intent(instruction, slots)
    if errors:
        return {'status': 'invalid_model_output', 'intent': None, 'errors': errors}
    text = re.sub(r'\s+', '', instruction)
    if slots['action'] == 'unsupported':
        status = 'unsupported'
    elif (slots['lane_relation'] not in {None, 'same_lane'} or slots['direction'] not in {None, 'ahead'}
          or slots['target_category'] not in {None, 'vehicle', 'car', 'truck', 'bus'}
          or re.search(UNSUPPORTED_SELECTION, text, re.I)):
        status = 'outside_current_follow_scope'
    elif slots['direction'] != 'ahead' or slots['target_category'] is None:
        status = 'under_specified'
    else:
        status = 'parsed'
    return {'status': status, 'intent': slots, 'errors': []}


class FollowLanguageParser:
    def __init__(self, model_path=MODEL_PATH, device='cuda'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side='left')
        if device == 'cuda':
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True).to(device)
        self.model.eval()

    def _generate(self, content):
        prompts = [self.tokenizer.apply_chat_template([{'role': 'user', 'content': item}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for item in content]
        inputs = self.tokenizer(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                         temperature=None, top_p=None, top_k=None,
                                         pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def parse(self, instructions):
        content = [prompt(text) for text in instructions]
        first = self._generate(content)
        results = [parse_model_answer(text, raw) for text, raw in zip(instructions, first, strict=True)]
        indices = [i for i, item in enumerate(results) if item['status'] == 'invalid_model_output']
        final = list(first)
        if indices:
            repair_prompts = [
                content[i] + '\n上次的模型输出：' + json.dumps(first[i], ensure_ascii=False)
                + '\n未通过的字段检查：' + '；'.join(results[i]['errors'])
                + '\n请依照原指令自行更正，再给一个完整JSON。'
                for i in indices
            ]
            for i, corrected in zip(indices, self._generate(repair_prompts), strict=True):
                final[i] = corrected
                results[i] = parse_model_answer(instructions[i], corrected)
        return [dict(instruction=text, raw_model_output=raw, first_model_output=initial,
                     repair_attempted=i in indices, **result)
                for i, (text, raw, initial, result) in enumerate(zip(instructions, final, first, results, strict=True))]
