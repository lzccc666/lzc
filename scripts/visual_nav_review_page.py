"""Standalone second-reader ballot. No predictions or tentative answers are embedded."""

from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image

from conceptgraph.navigation.visual_review import D, R, crop, read


def photo(im, w):
    im.thumbnail((w, int(w * 0.85)))
    buf = BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=93)
    return '<img loading="lazy" src="data:image/jpeg;base64,' + b64encode(buf.getvalue()).decode() + '">'


def ballot(kind, k, options):
    return (
        f'<select data-kind="{kind}" data-id="{escape(str(k))}"><option value="">待审核</option>'
        + "".join(f'<option value="{val}">{label}</option>' for val, label in options)
        + "</select>"
    )


def main():
    items = read(D / "colors.json")
    frames = {f["frame"]: f for f in read(D / "blind.json")}
    cat = read(D / "catalog.json")
    groups = {}
    seen = set()
    for row in items:
        if row["key"] in seen:
            continue
        seen.add(row["key"])
        groups.setdefault(row["frame"], {})[row["id"]] = row["key"]
    questions = read(D / "questions.json")
    html = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>道路图像独立复核</title>
<style>body{background:#f2f5f6;color:#112d40;max-width:1100px;margin:auto;font:16px/1.55 system-ui;padding:1rem}
nav{position:sticky;top:0;background:#112d40;color:white;display:flex;align-items:center;justify-content:space-between;padding:12px;z-index:1}article{background:white;padding:18px;margin:24px 0}
section{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:194px}figure img{object-fit:contain;display:block;width:100%;height:145px;background:#edf2f3}img{max-width:100%;cursor:zoom-in}select,button{border:1px solid #a0b2bf;padding:7px;background:white;border-radius:4px;font-size:15px}button{cursor:pointer}select.done{background:#daf1ea}label{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:8px}small{color:#456}dialog{max-width:95vw;border:0}dialog img{max-height:85vh;width:min(1050px,85vw);object-fit:contain;cursor:zoom-out}</style>
<h1>道路图像独立复核</h1><p>请先看原图与对应裁剪，按车身漆面选择主色。银色归入灰色，受遮挡、反光或曝光影响时选“看不清”。再独立判断指令所指的节点。多个对象均合理时选“有歧义”，不应猜测。距离按节点到前相机的水平距离计算。点击图片可放大。</p>
<nav><span id="progress"></span><button id="download">导出审核 CSV</button></nav><dialog id="viewer"></dialog>"""
    ]
    opts = list(
        zip(
            "black white gray blue red green brown yellow orange other unclear".split(),
            "黑 白 灰或银 蓝 红 绿 棕 黄 橙 其他 看不清".split(),
        )
    )
    for fid, lookup in groups.items():
        f = frames[fid]
        html.append("<article><h2>" + fid + "</h2>" + photo(Image.open(f["image"]), 1050) + "<section>")
        choices = []
        for node in f["members"]:
            nid = node["id"]
            key = node["key"]
            short = nid.split("-")[0][0].upper() + str(int(nid.split("-")[1]))
            choices.append((nid, short))
            html.append(f'<figure><b>{short}</b>　{node["d"]:.2f} m')
            if key:
                o = cat[key]
                html.append(photo(crop(o), 450) + f'<small>{o["camera"]}　帧 {o["frame"]}</small><br>')
            else:
                html.append("<p>无合格裁剪</p>")
            if nid in lookup:
                html.append(ballot("color", lookup[nid], opts))
            html.append("</figure>")
        html.append("</section>")
        for q in questions:
            if q["frame"] == fid:
                html.append(
                    f'<label>{q["id"]}　{escape(q["text"])}'
                    + ballot(
                        "task",
                        q["id"],
                        choices + [("none", "无匹配"), ("unclear", "看不清"), ("ambiguous", "有歧义")],
                    )
                    + "</label>"
                )
        html.append("</article>")
    html.append(r"""<script>
const all=[...document.querySelectorAll('select')], key=s=>'visualNavBlindV1_'+s.dataset.kind+s.dataset.id;
function refresh(){for(let s of all)s.className=s.value?'done':'';document.querySelector('#progress').textContent='已复核 '+all.filter(s=>s.value).length+' / '+all.length+' 项'}
for(let s of all){try{s.value=localStorage.getItem(key(s))||''}catch{}s.onchange=()=>{refresh();try{localStorage.setItem(key(s),s.value)}catch{}}}refresh();
const dialog=document.querySelector('dialog'); document.querySelectorAll('img').forEach(im=>im.onclick=()=>{dialog.replaceChildren(im.cloneNode());dialog.showModal()});dialog.onclick=()=>dialog.close();
document.querySelector('button').onclick=()=>{let a=document.createElement('a');a.download='independent_review.csv';a.href=URL.createObjectURL(new Blob(['\uFEFFkind,id,human_label\n'+all.map(s=>[s.dataset.kind,s.dataset.id,s.value].join(',')).join('\n')],{type:'text/csv'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script></html>""")
    msg = "".join(html)
    assert msg.count("<select ") == len(seen) + len(questions) == 114
    (R / "独立审核.html").write_text(msg)


if __name__ == "__main__":
    main()
