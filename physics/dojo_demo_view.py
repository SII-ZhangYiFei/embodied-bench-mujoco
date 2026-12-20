"""Render the push audit to a single offline HTML file."""

import argparse
import json
from pathlib import Path

PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboDojo · 推 T 接触复盘</title>
<style>
:root{color-scheme:light;--ink:#132a38;--line:#d5e0de}
*{box-sizing:border-box}body{margin:0;background:#f4f7f5;color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:clamp(14px,4vw,45px)}
h1{font-size:clamp(24px,4vw,42px);line-height:1.2;margin:8px 0 16px}p{max-width:880px}
header,nav,.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{font-variant-numeric:tabular-nums;letter-spacing:.12em;font-weight:600;color:#42655c}
section{background:white;border:1px solid var(--line);border-radius:14px;padding:16px;margin:22px 0}
select,button{border:1px solid #8faeaa;background:white;color:inherit;border-radius:7px;padding:7px 10px;font:inherit}
button{cursor:pointer}button:hover{background:#e1eee9}
svg{display:block;width:100%;height:auto}input{flex:1;min-width:110px;accent-color:#156e67}
.bar{margin:12px 0;font-variant-numeric:tabular-nums}.bar output{min-width:120px}
small,footer{color:#456070;font-size:14px}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;white-space:nowrap}
th,td{padding:9px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}
.overflow{overflow:auto}svg text{font:14px system-ui,sans-serif;fill:#415767}
</style>
<main>
<header>ROBODOJO　/　PUSH T　·　25 Hz</header>
<h1>接触之后，T 块往哪走了？</h1>
<p>选择一条示范，沿时间轴对比头相机估计和两组 MuJoCo 回放。灰色轮廓为首帧估计的目标垫。表中距离按中心计算，角度为桌面航向差。</p>
<section>
<nav><label>示范 <select id="episode"></select></label>
<label>对照 <select id="compare"><option value="reference">参考材料和控制</option><option value="table_mu">只改桌面与红块摩擦</option><option value="pad_mu">只改指垫摩擦</option><option value="mass">只改红块质量</option></select></label>
<button id="contact">首次接触附近</button><button id="end">末帧</button></nav>
<svg id="chart" viewBox="0 0 920 460" aria-label="以毫米为单位的桌面俯视图"></svg>
<div class="bar"><button id="back" aria-label="上一个采样帧">−</button><input id="cursor" aria-label="采样点" type="range" min="0" step="1"><button id="next" aria-label="下一个采样帧">+</button><output id="clock"></output></div>
<div class="overflow"><table><thead><tr><th>来源</th><th>目标距离 mm</th><th>航向差 °</th><th>指垫接触</th><th>首次接触步</th></tr></thead><tbody id="stats"></tbody></table></div>
<p><small id="note"></small></p>
</section>
<footer>每 10 帧采样，并补上最后一帧。绿色点为源画面中可辨识的采样。轮廓交并比低于 0.75 时留空。相机帧 j 与已执行 j 次动作的状态比较，末帧仍有一个待执行动作。俯视图不含高度，表中角度也不能替代三维姿态判定。控制步末接触记录可能遗漏步内短时碰撞。图外物块的距离仍保留在表中。</footer>
</main>
<script>
const data=__DATA__;
const $=s=>document.getElementById(s), ep=$("episode"), cur=$("cursor"), choice=$("compare");
for (let d of data) ep.add(new Option(d.episode,d.episode));
const colors=["#008573","#2463ba","#b94f22"];
const project=([x,y])=>[460+.80*x,64-.80*y];
const vector=f=>[f.x_mm,f.y_mm,f.yaw_rad];
const values=()=>data[ep.selectedIndex];
const frames=()=>Object.keys(values().source_red).map(Number);
const get=(r,j)=>r?(j===0?r.initial:r.trace[j]):values().source_red[j]?.iou>=.75?vector(values().source_red[j]):null;
function shape(p,color,gray=false){
 const [x,y]=project(p), t=gray?"M-42 -34 H-22 V-10 H42 V10 H-22 V34 H-42 Z":"M-40 -30 H-20 V-10 H40 V10 H-20 V30 H-40 Z";
 return '<g transform="translate('+x+' '+y+') rotate('+(-p[2]*180/Math.PI)+') scale(.8)"><path d="'+t+'" fill="'+color+'" fill-opacity=".17" stroke="'+color+'" stroke-width="2.7"/><circle fill="'+color+'" r="4"/></g>';
}
function draw(){
 const d=values(), target=vector(d.target), keys=frames(), when=keys[+cur.value];
 const trials=[null,d.trials[0],d.trials.find(r=>r.physics===choice.value)];
 const names=["源画面估计","基线移植",choice.selectedOptions[0].text];
 let svg='<defs><clipPath id="area"><rect x="48" y="16" width="824" height="400"/></clipPath></defs><rect x="48" y="16" width="824" height="400" rx="6" fill="#f7f9f8"/>';
 for(let i=-500;i<=500;i+=100){let x=project([i,0])[0];svg+='<path d="M'+x+' 16 V416" stroke="#dfe8e5"/><text x="'+x+'" y="440" text-anchor="middle">'+i+'</text>'}
 for(let i=0;i>=-400;i-=100){let y=project([0,i])[1];svg+='<path d="M48 '+y+' H872" stroke="#dfe8e5"/><text x="42" y="'+(y+4)+'" text-anchor="end">'+i+'</text>'}
 svg+='<text x="884" y="440">mm</text><g clip-path="url(#area)">'+shape(target,"#69767b",true);
 let rows="";
 trials.forEach((r,k)=>{
   let points="", pen=false;
   for(let j of keys){if(j>when)break;let p=get(r,j);
     if(!p){pen=false;continue}
     if(!r){let [x,y]=project(p);svg+='<circle cx="'+x+'" cy="'+y+'" r="3.4" fill="'+colors[k]+'" stroke="white" stroke-width=".8"/>'}
     points+=(pen?"L":"M")+project(p).join(" ");pen=true}
   svg+='<path d="'+points+'" fill="none" stroke="'+colors[k]+'" stroke-width="2.6" stroke-linejoin="round"/>';
   let p=get(r,when);
   if(p)svg+=shape(p,colors[k]);
   let xy=p?Math.hypot(p[0]-target[0],p[1]-target[1]).toFixed(2):"—";
   let ang=p?(Math.acos(Math.cos(p[2]-target[2]))*180/Math.PI).toFixed(2):"—";
   let touch=r?(r.contact_steps.includes(when)?"是":"否"):"未知";
   rows+='<tr><td><i style="background:'+colors[k]+'"></i>'+names[k]+'</td><td>'+xy+'</td><td>'+ang+'</td><td>'+touch+'</td><td>'+(r?.contact_steps[0]??"—")+'</td></tr>';
 });
 $("chart").innerHTML=svg+"</g>";$("stats").innerHTML=rows;
 $("clock").value="第 "+when+" 帧 · "+(when/25).toFixed(2)+" s";
 $("note").textContent="完整执行 "+d.source_frames+" 个动作后，基线与所选对照的末步距离分别为 "+trials[1].xy_mm.toFixed(1)+" 和 "+trials[2].xy_mm.toFixed(1)+" mm。"+(trials[2].lifted?"所选对照触发过抬升违规。":"所选对照未触发抬升违规。");
}
function reset(){cur.max=frames().length-1;cur.value=cur.max;draw()}
ep.onchange=reset;cur.oninput=draw;choice.onchange=draw;
$("contact").onclick=()=>{cur.value=frames().findIndex(k=>k>=values().trials[0].contact_steps[0]);draw()};
$("end").onclick=reset;$("back").onclick=()=>{cur.stepDown();draw()};$("next").onclick=()=>{cur.stepUp();draw()};reset();
</script>
</html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = list(map(json.loads, args.trace.read_text().splitlines()))
    encoded = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    with args.output.open("x") as out:
        out.write(PAGE.replace("__DATA__", encoded))


if __name__ == "__main__":
    main()
