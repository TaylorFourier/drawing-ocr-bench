"""Build a self-contained error explorer from the published CSV files (standard library)."""

import argparse
import base64
import html
import json
from pathlib import Path

from score import ROOT, read_csv, summarize

PAGE = """<!doctype html>
<html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>工程标注 OCR 误差对照</title>
<style>
:root{color-scheme:light;--ink:#142f39;--green:#08654d;--brick:#a83312;--line:#d3ddd8}
*{box-sizing:border-box}
body{background:#f4f6f3;color:var(--ink);font:16px/1.6 system-ui,sans-serif;margin:0}
main{max-width:1130px;margin:auto;padding:42px 24px}
h1{margin:0;font-size:clamp(25px,4vw,42px);letter-spacing:-.03em;line-height:1.3}
h2{font-size:22px;margin:1.6em 0 .5em}
small,p{color:#455d65}p{margin:.5em 0 1.3em}
.kicker{color:var(--green);text-transform:uppercase;letter-spacing:.15em;font-size:12px;font-weight:750}
.sheet{background:white;border-radius:12px;overflow:auto;border:1px solid var(--line)}
table{border-collapse:collapse;text-align:left;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:12px 15px;white-space:nowrap}
tr:last-child td{border:0}
th{font-size:14px;color:#35525b;background:#edf1ed}
strong{color:var(--green)}
#filters{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0;align-items:center}
select,input{padding:9px 12px;border:1px solid #abbfba;background:white;color:var(--ink);
border-radius:6px;font:inherit;max-width:100%}
input{width:225px}
.output{font:18px ui-monospace,monospace;white-space:pre}
.miss{color:var(--brick);background:#fff5ef}
.correct{color:var(--green)}
.tile{display:block;background-image:url(data:image/png;base64,@IMAGE@);background-repeat:no-repeat}
td small{display:block;font-size:12px}
#count{margin-left:auto;font-weight:700}
.foot{font-size:14px}
@media(max-width:650px){main{padding:24px 12px}th,td{padding:10px}#count{margin-left:0}}
</style>
<main>
<p class="kicker">Drawing OCR &nbsp; / &nbsp; Recognition only</p>
<h1>图纸上的小数点与直径符号，读对了吗？</h1>
<p>30 条合成标注 × 两种字体 × 三种显示效果，共 180 张单行裁片。这里比较原始权重的识别结果，不含文字检测。</p>
<div class="sheet"><table><thead><tr><th>识别器</th><th>整行完全匹配</th><th>忽略空白后匹配</th><th>字符错误率</th><th>耗时中位数</th></tr></thead>
<tbody>@SUMMARY@</tbody></table></div>
<p class="foot">字符错误率为编辑距离总和除以参考字符总数。两套推理后端不同，耗时仅反映本机配置。下方可查看原始裁片，逐字核对相似符号。</p>
<h2>逐条查看</h2>
<div id="filters">
<select id="match" aria-label="匹配情况"><option value="errors">至少一方读错</option><option value="diff">两者结果不同</option>
<option value="one">仅 OpenOCRv2 正确</option><option value="two">仅 PP-OCRv6 正确</option>
<option value="wrong">两者都读错</option>
<option value="both">两者都正确</option><option value="all">全部裁片</option></select>
<select id="style" aria-label="图像条件"><option value="">全部样式</option><option value="regular">常规</option>
<option value="small">小字</option><option value="faint">浅色</option></select>
<input id="search" type="search" aria-label="查找标注或识别文本" placeholder="搜索字符，例如 ⌀ 或 ±">
<span id="count" aria-live="polite"></span>
</div>
<div class="sheet"><table><thead><tr><th>实际输入</th><th>参考标注</th><th>OpenOCRv2-CTC</th><th>PP-OCRv6 Medium</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="foot">橙色表示整行与标注不完全一致。匹配保留空白、大小写及 Unicode 码位。⌀、ø 和 ∅ 的含义不同。每条标注有六种呈现，样本来自合成数据，不能推断真实工程图的准确率。</p>
</main>
<script>
const data=@ROWS@;
const el=id=>document.getElementById(id);
const styles={regular:'常规',small:'小字',faint:'浅色'};
function cell(tr,text,cls){
  const td=tr.insertCell();td.textContent=text;td.className=cls;return td;
}
function render(){
  const tbody=el('rows');tbody.replaceChildren();
  let n=0;
  for(const [ref,a,b,font,style,x,y,w,h] of data){
    const one=a===ref,two=b===ref;
    if(!({errors:!one||!two,diff:a!==b,one:one&&!two,two:two&&!one,wrong:!one&&!two,both:one&&two,all:true})[el('match').value])continue;
    if(el('style').value && style!==el('style').value)continue;
    if(![ref,a,b].some(s=>s.includes(el('search').value)))continue;
    const tr=tbody.insertRow();n++;
    const td=cell(tr,'','');const tile=document.createElement('span');tile.className='tile';
    Object.assign(tile.style,{width:w+'px',height:h+'px',backgroundPosition:'-'+x+'px -'+y+'px'});
    td.append(tile);
    const label=document.createElement('small');label.textContent=font+' · '+styles[style];td.append(label);
    cell(tr,ref,'output');cell(tr,a||'（空）','output '+(one?'correct':'miss'));cell(tr,b||'（空）','output '+(two?'correct':'miss'));
  }
  el('count').textContent=n+' / '+data.length+' 张';
}
el('filters').addEventListener('input',render); render();
</script></html>"""


def build(results, destination):
    stats = summarize(results, write=False)["all"]
    labels = read_csv(ROOT / "data/labels.csv")
    predictions = read_csv(results / "predictions.csv")
    rows = []
    for key, label in labels.items():
        pred = predictions[key]
        rows.append(
            [
                label["text"],
                pred["openocr"],
                pred["rapidocr"],
                label["font"],
                label["style"],
                *(int(label[k]) for k in ("x", "y", "width", "height")),
            ]
        )
    table = []
    for key, title in (("openocr", "OpenOCRv2-CTC"), ("rapidocr", "PP-OCRv6 Medium")):
        s = stats[key]
        table.append(
            f"<tr><td>{html.escape(title)}</td><td><strong>{s['exact']} / {s['n']}</strong></td>"
            f"<td>{s['ignore_whitespace']} / {s['n']}</td><td>{s['cer_pct']:.2f}%</td>"
            f"<td>{s['median_ms']:.1f} ms</td></tr>"
        )
    data = json.dumps(rows, ensure_ascii=True).replace("<", r"\u003c")
    image = base64.b64encode((ROOT / "data/crops.png").read_bytes()).decode()
    page = (
        PAGE.replace("@IMAGE@", image)
        .replace("@SUMMARY@", "".join(table))
        .replace("@ROWS@", data)
    )
    destination.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=Path("report.html"))
    args = parser.parse_args()
    build(args.results, args.out)
