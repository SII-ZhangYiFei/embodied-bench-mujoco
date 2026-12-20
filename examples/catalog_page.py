"""Build a self-contained command browser from ./run emb.catalog --json."""

import argparse
import json
from pathlib import Path

from emb.catalog import FAMILIES

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MuJoCo · 仿真任务目录</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f6;color:#183640;font:15px/1.55 system-ui,sans-serif}
header{background:#0f303c;color:white}main,header div{max-width:1120px;padding:26px 24px;margin:auto}
h1{font-size:31px;letter-spacing:.03em;margin:7px 0}small{color:#89d9c6;letter-spacing:.14em}
p{margin:6px 0;color:#c4d9e1}input,button{font:inherit;padding:8px 14px;border-radius:7px;
background:white;color:inherit;border:1px solid #d0dede}button{cursor:pointer}button:disabled{opacity:.4;cursor:auto}
button:hover:not(:disabled),button.current{background:#075e56;color:white}
input{width:100%;padding:15px;font-size:17px;margin-bottom:16px}
nav,article,section,footer{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
section{justify-content:space-between;margin:20px 0 10px}
article{border-top:1px solid #d8e2e2;padding:14px 0;justify-content:space-between}
article div{max-width:calc(100% - 100px);overflow-wrap:anywhere}
label{font-size:12px;font-weight:650;color:#187568;margin-right:14px}
code{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap}b{display:block;margin:2px 0}
footer{justify-content:center;margin:20px 0}aside{color:#8d430f}
@media(max-width:620px){main,header div{padding:16px}article div{max-width:100%}button{font-size:13px}}
</style>
<header><div><small>EMBODIED BENCH　/　MUJOCO</small><h1>仿真任务目录</h1>
<p>选一个套件或搜索任务，复制命令到已配置依赖的仓库根目录运行。</p>
<p>数字包括任务、扰动和多智能体分组。能列出配置不代表策略已通过任务。</p></div></header>
<main><input id="q" type="search" aria-label="检索" placeholder="搜索英文任务名或指令，例如 picking_up_trash、Pusher、cartpole">
<nav></nav><aside></aside><section></section><div id="list"></div><footer></footer></main>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
const data=JSON.parse(document.querySelector('#data').textContent);
let group='',page=0;
const find=s=>document.querySelector(s), limit=30;
function add(el,tag,text){const item=document.createElement(tag);item.textContent=text;el.append(item);return item}
function action(el,text,fn){const item=add(el,'button',text);item.onclick=fn;return item}
for(const key of Object.keys(data.unavailable))add(find('aside'),'div',key+' · '+data.unavailable[key]);
function refresh(){
 const words=find('#q').value.toLowerCase().trim().split(/\\s+/);
 const rows=data.matches.filter(r=>(!group||group===r.family)&&words.every(w=>
 (r.family+' '+r.command+' '+r.description).toLowerCase().includes(w)));
 find('nav').replaceChildren();
 for(const [key,name] of Object.entries({'':'全部',...data.labels})){
  const btn=action(find('nav'),name+'  '+(data.counts[key]??data.matches.length),
    ()=>{group=key;page=0;refresh()});if(key===group)btn.className='current'}
 const list=find('#list');list.replaceChildren();
 find('section').textContent=rows.length?'共 '+rows.length+' 条匹配，显示第 '+(page*limit+1)+'–'+Math.min((page+1)*limit,rows.length)+' 条':'没有匹配项，请更换关键词或套件。';
 for(const r of rows.slice(page*limit,(page+1)*limit)){
   const card=add(list,'article',''), info=add(card,'div','');
   add(info,'label',data.labels[r.family]);add(info,'b',r.description||r.task);
   const line=add(info,'code',r.command);
   const btn=action(card,'复制命令',async()=>{
     try{await navigator.clipboard.writeText(r.command);btn.textContent='已复制'}
     catch{const sel=getSelection();sel.selectAllChildren(line);btn.textContent='请复制选中内容'}
   });
 }
 const footer=find('footer');footer.replaceChildren();
 const flip=n=>{page+=n;refresh();scrollTo(0,0)};
 action(footer,'上一页',()=>flip(-1)).disabled=page===0;
 action(footer,'下一页',()=>flip(1)).disabled=(page+1)*limit>=rows.length;
}
find('#q').oninput=()=>{page=0;refresh()};refresh();
</script></html>"""


def build(source, destination):
    data = json.loads(source.read_text())
    data["labels"] = {f: FAMILIES[f].split(" · ")[0] for f in data["counts"]}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    destination.write_text(PAGE.replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
