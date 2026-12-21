"""Parse new spoken requests with the same Qwen backbone. No graph/image/label input."""

import fcntl
import time

import torch
from transformers import AutoTokenizer

from conceptgraph.navigation.visual_review import D, R, read, run, write
from conceptgraph.vlm.qnext_20261124 import MODEL, load_model
from scripts.qwen_intent_graph_20261208 import generate

prompt = """将车载指令提取为一行JSON。动作选接近、停车、跟车。颜色用中文单字黑白灰红蓝绿黄或无，银灰算灰。相对方位仅指两物体之间，取左、右、前、后、左前、右前、无。名次默认为1。车型没有明确提及时填无。静止指目标已经停着。格式如下。
开到黄车旁边。 → {"动作":"接近","目标":"小汽车","颜色":"黄","车型":"无","参照":"无","参照颜色":"无","方位":"无","名次":1,"静止":false}
在停着的蓝车旁停一下。 → {"动作":"停车","目标":"小汽车","颜色":"蓝","车型":"无","参照":"无","参照颜色":"无","方位":"无","名次":1,"静止":true}
去红车后面那辆黑车附近。 → {"动作":"接近","目标":"小汽车","颜色":"黑","车型":"无","参照":"小汽车","参照颜色":"红","方位":"后","名次":1,"静止":false}
跟着本车道的灰色SUV。 → {"动作":"跟车","目标":"小汽车","颜色":"灰","车型":"suv","参照":"无","参照颜色":"无","方位":"无","名次":1,"静止":false}
去蓝色小汽车右边那辆车旁边。 → {"动作":"接近","目标":"小汽车","颜色":"无","车型":"无","参照":"小汽车","参照颜色":"蓝","方位":"右","名次":1,"静止":false}
"""


def main():
    p = D / "questions.json"
    out = run("language1", [p], prompt=prompt, model=str(MODEL), batch=1)
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock, (
        out / "outputs.jsonl"
    ).open("x") as fp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.manual_seed(17)
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
        m = load_model().eval()
        for q in read(p):
            start = time.perf_counter()
            s = generate(m, tok, [prompt + q["text"] + " → "])[0]
            write(fp, dict(**q, output=s, seconds=time.perf_counter() - start))
            fp.flush()


if __name__ == "__main__":
    main()
