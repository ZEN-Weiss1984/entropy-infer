"""Render actual-token cases for human annotation. Python 3.8+, standard library.

python render_cases.py --input OUT/cases.json --tokenizer experiment/models/Qwen3-8B/tokenizer.json --out ABCD-cases.html
Supply --check-tokenizers to verify all stored prompts and responses with the tokenizers package.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ByteTokens:
    """Invert Qwen's byte-level BPE without stripping special markers."""
    def __init__(self, raw):
        cfg = json.loads(raw)
        check(cfg['decoder']['type']=='ByteLevel' and cfg['model']['type']=='BPE',
              'expected the Qwen3 byte-level tokenizer')
        kept = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
        replace = {n:k+256 for k,n in enumerate(sorted(set(range(256))-kept))}
        reverse = {chr(replace.get(n,n)):n for n in range(256)}
        self.mapping = {k:bytes(reverse[c] for c in text)
                        for text,k in cfg['model']['vocab'].items()}
        for tok in cfg['added_tokens']:
            self.mapping[tok['id']]=tok['content'].encode('utf8')

    def join(self, ids):
        return b''.join(self.mapping[i] for i in ids)

    def show(self, idx):
        if idx not in self.mapping:
            return '[未映射 ID '+str(idx)+']'
        try:
            return self.mapping[idx].decode('utf8')
        except UnicodeDecodeError:
            return '[UTF-8 字节 '+self.mapping[idx].hex(' ')+']'


def u16(text):
    return len(text.encode('utf-16-le'))//2


def continued(b):
    return b&0xc0==0x80


def boundaries(buf, start, stop, text):
    """Highlight the containing codepoint if a BPE boundary bisects UTF-8.

    Browser offsets use UTF-16. The raw token bytes / ID remain authoritative.
    """
    lo,hi=start,stop
    while lo>0 and continued(buf[lo]):
        lo-=1
    while hi<len(buf) and continued(buf[hi]):
        hi+=1
    a,b,c=(piece.decode('utf8','replace') for piece in (buf[:lo],buf[lo:hi],buf[hi:]))
    check(a+b+c==text and b, 'cannot align selected token with decoded text')
    return u16(a),u16(a+b),lo!=start or hi!=stop


def prepare(data, tok, verify=None):
    entries = []
    traces = {}
    cache = {}
    check(data['schema']==1 and data['cases'], 'missing cases')
    for tid, t in data['traces'].items():
        check(t['trace_id']==tid and not t['truncated'], 'expected complete answer')
        prompt = tok.join(t['prompt_ids']).decode('utf8','replace')
        buf = tok.join(t['response_ids'])
        text = buf.decode('utf8','replace')
        bad = text.encode('utf8')!=buf
        if verify:
            check(verify.decode(t['prompt_ids'],skip_special_tokens=False)==prompt,
                  'prompt decode mismatch '+tid)
            check(verify.decode(t['response_ids'],skip_special_tokens=False)==text,
                  'answer decode mismatch '+tid)
        offsets = array('I',[0])
        for k in t['response_ids']:
            offsets.append(offsets[-1]+len(tok.mapping[k]))
        check(offsets[-1]==len(buf), tid)
        cache[tid]=(buf,offsets)
        traces[tid]=dict(question=t['problem'],prompt=prompt,answer=text,
                         n=len(t['response_ids']),prompt_n=len(t['prompt_ids']),utf8_loss=bad)
    for case in data['cases']:
        tid = case['trace_id']
        t = data['traces'][tid]
        i = case['pos']
        check(case['qid']==t['qid'] and 0<=i<len(t['response_ids']) and
              case['token_id']==t['response_ids'][i], 'actual sampled token mismatch')
        check(len(case['js'])==36 and abs(case['js'][-1])<1e-6,'unexpected probe')
        first=next(j for j,x in enumerate(case['js'],1) if x<=.5)
        stable=1+max((j for j,x in enumerate(case['js'],1) if x>.5), default=0)
        check(first==case['depth'] and stable==case['stable_depth'] and
              case['cell']=='ABCD'[2*int(first>=31)+int(case['H']>=data['p80'])],
              'inconsistent depth or entropy label')
        buf,offsets=cache[tid]
        a,b=offsets[i:i+2]
        check(buf[a:b]==tok.mapping[case['token_id']], 'incorrect token offsets')
        start,stop,spans=boundaries(buf,a,b,traces[tid]['answer'])
        # Full model prefix for this action consists of prompt IDs plus response IDs [:i].
        # Split UTF-8 sequences may display a replacement glyph at that boundary.
        prefix_fragment=buf[:a].decode('utf8','replace') if spans else None
        entry=dict(case, token=tok.show(case['token_id']), token_bytes=buf[a:b].hex(' '),
                   alt1=tok.show(case['top1']),alt2=tok.show(case['top2']),
                   start=start,stop=stop,spans=spans,prefix_fragment=prefix_fragment)
        entries.append(entry)
    check(len({x['case_id'] for x in entries})==len(entries),'repeated case')
    return dict(p80=data['p80'],regime=data['regime'],model=data['model'],seed=data['seed'],
                traces=traces,cases=entries)


def render(source, tokenizer, destination, strict=False, blind=None):
    raw=source.read_bytes()
    data=json.loads(raw)
    tok=tokenizer.read_bytes()
    check(digest(tok)==data['tokenizer_sha256'],'tokenizer does not match frozen checkpoint')
    verify=None
    if strict:
        from tokenizers import Tokenizer
        verify=Tokenizer.from_file(str(tokenizer))
    obj=prepare(data,ByteTokens(tok),verify)
    obj['fingerprint']=digest(raw)
    if blind:
        annotations=[json.loads(s) for s in blind.read_bytes().splitlines() if s.strip()]
        index={a["case_id"]:a for a in annotations}
        check(len(annotations)==len(index)==len(obj['cases']),'incomplete or duplicate annotations')
        for c in obj['cases']:
            a=index[c["case_id"]]
            c["trial"]="AI 局部盲读 · "+a["label"]+"（把握"+a["confidence"]+"）　"+a["comment"]
    # Embed untrusted model text as JSON. Display only through text nodes.
    safe=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    safe=safe.replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    page=HTML.replace('__DATA__',safe)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(page,encoding='utf8')
    print(destination,len(obj['cases']),'checked response spans in',len(obj['traces']),'traces',
          'UTF8 replacement traces',sum(t['utf8_loss'] for t in obj['traces'].values()),
          'split tokens',sum(t['spans'] for t in obj['cases']))


HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>Qwen3-8B · 真实生成位置盲标</title>
<style>
:root{color-scheme:light dark;--bg:#f3f5f4;--card:white;--fg:#172935;--muted:#536673;--line:#d1ddde;--accent:#00655e;--light:#e6f4f1;--mark:#f8cf67;--warn:#86530a}
@media(prefers-color-scheme:dark){:root{--bg:#121b21;--card:#1b272e;--fg:#f2f6f7;--muted:#aec1cb;--line:#405863;--accent:#82dfca;--light:#223e3c;--mark:#f8cf67;--warn:#fac275}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.62 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto;padding:22px clamp(12px,3vw,40px)}
h1,h2,h3,p,pre{margin:0}
h1{font-size:clamp(22px,3vw,30px);letter-spacing:-.5px}
h2{font-size:17px;margin-bottom:10px}
h3{font-size:14px;margin:14px 0 4px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.wide{justify-content:space-between}
.small,small{font-size:13px;color:var(--muted)}
.brand{color:var(--accent);font-weight:700;font-size:13px;letter-spacing:.05em}
header,.nav{margin-bottom:15px}
.nav{padding:12px 0;border-block:1px solid var(--line)}
button,select,input,textarea{color:inherit;font:inherit;max-width:100%}
button,select,textarea,input[type=text],.file{font-size:14px;border:1px solid var(--line);border-radius:8px;padding:7px 12px;background:var(--card)}
button,select,summary,.file,input[type=checkbox]{cursor:pointer}
button:hover,.file:hover,button[aria-pressed=true]{background:var(--light);color:var(--accent);border-color:var(--accent)}
button[aria-pressed=true]{font-weight:700}
button:disabled{cursor:default;opacity:.5}
input[type=checkbox]{accent-color:var(--accent);width:16px;height:16px;vertical-align:middle}
input[type=text],textarea{width:100%}
textarea{resize:vertical;min-height:70px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(295px,32%);gap:18px;align-items:start}
article,aside{min-width:0}
section{padding:18px;background:var(--card);border-radius:13px;border:1px solid var(--line);margin-bottom:14px}
pre,code,.mono{font-family:Consolas,"SFMono-Regular",monospace;font-size:14px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
#question{font-size:14px}
.text{padding:16px;border:1px solid var(--line);border-radius:8px;max-height:490px;overflow:auto;scrollbar-gutter:stable}
mark{background:var(--mark);color:#332306;font-weight:bold;padding:2px 0;border-radius:2px;box-decoration-break:clone;-webkit-box-decoration-break:clone}
.token{padding:3px 8px;border-radius:5px;max-width:100%;font-size:19px}
.hint{color:var(--warn);font-size:13px}
.tags label{display:flex;align-items:center;gap:8px;padding:5px 0;cursor:pointer}
label:has(input:checked){color:var(--accent);font-weight:600}
summary{font-size:14px;color:var(--accent)}
details{margin-top:12px}
.measures{display:flex;gap:7px;flex-wrap:wrap}
.measures span{background:var(--light);color:var(--accent);border-radius:7px;padding:4px 8px;font-size:14px;font-weight:600}
.spark{display:grid;grid-template-columns:repeat(36,1fr);height:78px;gap:2px;align-items:end;margin:10px 0 3px;background:linear-gradient(to top,transparent 49%,var(--muted) 49%,var(--muted) 50%,transparent 50%)}
.spark i{background:var(--accent);opacity:.75}
#status{min-height:22px;color:var(--accent);margin-top:7px}
.file:focus-within{outline:2px solid var(--accent)}
.file input{position:absolute;width:1px;height:1px;opacity:0}
button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible,summary:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
@media(max-width:880px){.layout{grid-template-columns:1fr}.tags{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr))}section{padding:14px}.text{padding:11px}}
@media(pointer:coarse){button,select,.file,.tags label{min-height:44px}}
</style>
</head>
<body><main>
<header>
<div id="brand" class="brand"></div>
<h1>这个位置实际生成了什么？</h1>
<p class="small">先结合原题、前缀和后续回答判断这个词在句中的作用。标注前隐藏分组、候选与判题结果。示例按层次抽取，不用于直接估计总体占比。</p>
</header>
<div class="nav row wide">
<div class="row"><button id="prev">上一例</button><select id="jump" aria-label="选择案例"></select><button id="next">下一例</button><button id="todo">下一条未标注</button></div>
<div class="row"><span class="small" id="done"></span><button id="export">导出标注</button><label class="file">载入标注<input type="file" id="upload" accept=".json,application/json"></label></div>
</div>
<div class="layout">
<article>
<section><div class="row wide"><h2>题目</h2><small id="origin"></small></div><pre id="question" lang="en"></pre></section>
<section>
<div class="row wide"><h2>本次实际输出</h2><small id="position"></small></div>
<div class="row"><mark id="token" class="token mono"></mark><small id="tokenId"></small></div>
<p class="small">␠ 表示空格　↵ 表示换行　⇥ 表示制表符。原文保留实际字符。</p>
<p id="warning" class="hint"></p>
<div class="row" style="margin:14px 0 10px" aria-label="查看范围"><button id="context">局部上下文</button><button id="prefix">完整输入前缀</button><button id="all">完整生成序列</button><button id="locate">定位当前词</button></div>
<p id="caption" class="small" style="margin-bottom:7px"></p>
<pre class="text" lang="en" id="text"></pre>
<div class="row wide" style="margin-top:10px"><small id="viewInfo"></small><button id="save">下载当前范围原文</button></div>
<details><summary>原生输入模板与题目</summary><pre class="text" id="prompt" lang="en"></pre></details>
<details><summary>查看思考段之后的最终回答</summary><pre id="final" class="text" lang="en"></pre></details>
</section>
<section><h2>模型读出</h2><p class="small">建议先提交独立判断。候选由前缀回放得到，实际采样词可能在前两名之外。</p>
<button id="show" style="margin-top:8px">揭示本例的分组与候选</button>
<div id="reveal" hidden>
<div class="measures" id="measures" style="margin-top:14px"></div>
<div id="alts" class="mono" style="margin-top:10px"></div>
<details id="comparison" style="margin-top:12px"><summary>查看 AI 试标意见（仅供对照）</summary><p id="trial"></p><p class="small">试标只看题面和局部文本，未看到分组。该意见不计入你的标注。</p></details>
<p class="small" id="cut"></p>
<h3>各层与末层的 JSD（bit）</h3>
<div class="spark" aria-hidden="true" id="spark"></div>
<div class="row wide small"><span>第 1 层</span><span>横线为 0.5 bit</span><span>第 36 层</span></div>
<details><summary>各层数值与采样规则</summary><pre id="values"></pre><p class="small" id="rule"></p></details>
</div>
</section>
</article>
<aside>
<section>
<div class="row wide"><h2>独立标注</h2><small id="blind"></small></div>
<p class="small">先标记目标 token 本身的作用，可多选。证据不足时选“无法判断”。</p>
<div class="tags" id="tags" style="margin-top:8px"></div>
<h3><label for="step">所在句或步骤主要在做什么？</label></h3>
<select id="step"><option>尚未判断</option><option>复述或排版</option><option>定义变量或对象</option><option>计算或化简</option><option>推导或判断条件</option><option>探索或选择路径</option><option>回退或切换策略</option><option>核查或纠错</option><option>表达困难</option><option>作答或总结</option><option>其他</option><option>无法判断</option></select>
<h3><label for="comment">依据与可替换表达</label></h3><textarea id="comment" placeholder="可摘录前后短语，说明为什么。"></textarea>
<div class="row wide" style="margin-top:6px"><label for="confidence">把握</label><select id="confidence"><option>未评估</option><option>高</option><option>中</option><option>低</option></select></div>
<div class="row wide" style="margin-top:10px"><button id="submit">记录并继续</button><button id="clear">清除本例标注</button></div>
<div class="small" id="status" role="status"></div>
<h3><label for="annotator">标注人代号</label></h3><input type="text" id="annotator" maxlength="80" placeholder="例如 R1">
<p class="small" style="margin-top:8px">标注仅保留在当前页面内存。关闭或刷新前请导出 JSON 文件。导出会记录是否看过本例分组以及首次揭示前的判断。</p>
</section>
<section>
<h2>样本范围</h2>
<p class="small" id="scope"></p>
<details><summary>数据校验</summary><p class="small mono" id="digest"></p></details>
</section>
</aside>
</div></main>
<script type="application/json" id="dataset">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id), db=JSON.parse(el('dataset').textContent);
const list=db.cases, traces=db.traces;
const names=['固定表达','格式或语法补全','简单的局部延续','多种等价表达','不同的语言组织方式','数学计算结果','逻辑判断或条件约束','关键变量或对象的选择','推理路径选择','策略切换','尚未解决的困难','验证或纠错','其他','无法判断'];
const text=(id,t)=>{el(id).textContent=t}, visible=x=>x.replace(/ /g,'␠').replace(/\n/g,'↵').replace(/\t/g,'⇥').replace(/\r/g,'␍');
const obj=()=>Object.create(null);
let notes=obj(),seen=obj(),prior=obj(), index=0,mode='context',shown='',focus=null,changed=false;
const cases=()=>list[index], current=()=>traces[cases().trace_id], key=()=>cases().case_id;
const probability=x=>x<.0001?x.toExponential(4):(100*x).toFixed(4)+'%';
const entropy=x=>x<.0001?x.toExponential(3):x.toFixed(5);
const listInputs=[];
function signal(s){text('status',s)}
function updateProgress(){
  let count=0;
  list.forEach((c,j)=>{
    const filled=!!notes[c.case_id]?.labels.length;
    count+=Number(filled);
    el('jump').options[j].textContent=(filled?'✓ ':'')+'案例 '+(j+1)+' / '+list.length;
  });
  text('done','已标注 '+count+' / '+list.length);
  text('blind',seen[key()]?'本例已揭示过':'尚未揭示');
}
function record(){
  const labels=listInputs.filter(c=>c.checked).map(c=>c.value);
  notes[key()]={labels,step:el('step').value,comment:el('comment').value,confidence:el('confidence').value};
  changed=true;updateProgress();
}
function loadNote(){
  const n=notes[key()]||{};
  listInputs.forEach(c=>c.checked=(n.labels||[]).includes(c.value));
  el('comment').value=n.comment||'';
  el('step').value=n.step||'尚未判断';
  el('confidence').value=n.confidence||'未评估';
  updateProgress();
}
function scrollToToken(){
  const box=el('text');
  if(!focus){box.scrollTop=box.scrollHeight;return}
  box.scrollTop+=focus.getBoundingClientRect().top-box.getBoundingClientRect().top-box.clientHeight*.43;
}
function view(v){
  mode=v;
  const a=cases(),t=current(),box=el('text');
  ['context','prefix','all'].forEach(id=>el(id).setAttribute('aria-pressed',String(v===id)));
  box.replaceChildren();focus=null;
  if(v==='prefix'){
    shown=t.prompt+(a.prefix_fragment??t.answer.slice(0,a.start));box.textContent=shown;
    text('caption','原始模型输入与已生成的全部前缀，截止到本次实际输出之前。');
    text('viewInfo',(t.prompt_n+a.pos)+' 个输入 token');
    text('locate','定位前缀末尾');
  }else{
    let from=v==='all'?0:Math.max(0,a.start-420),until=v==='all'?t.answer.length:Math.min(t.answer.length,a.stop+420);
    if(from&&/[\uDC00-\uDFFF]/.test(t.answer[from])) from--;
    if(until<t.answer.length&&/[\uDC00-\uDFFF]/.test(t.answer[until])) until++;
    shown=t.answer.slice(from,until);
    focus=document.createElement('mark');
    focus.textContent=t.answer.slice(a.start,a.stop);
    box.append(document.createTextNode(t.answer.slice(from,a.start)),focus,document.createTextNode(t.answer.slice(a.stop,until)));
    text('caption',v==='all'?'从首个输出 token 到生成结束。保留思考边界和真实结束符。':'当前词前后约 420 个字符。黄色标记位于真实生成文本中。');
    text('viewInfo',v==='all'?t.n.toLocaleString()+' 个输出 token':(from?'前文已省略':'从首词开始')+' · '+(until<t.answer.length?'后文已省略':'直到末词'));
    text('locate','定位当前词');
  }
  requestAnimationFrame(scrollToToken);
}
function reveal(){
  const a=cases(),id=key();
  if(!seen[id]){
    prior[id]=notes[id]?JSON.parse(JSON.stringify(notes[id])):{labels:[],comment:'',confidence:'未评估'};
    seen[id]=true;changed=true;
  }
  el('reveal').hidden=!el('reveal').hidden;
  el('comparison').open=false;el('comparison').hidden=!a.trial;text('trial',a.trial||'');
  text('show',el('reveal').hidden?'揭示本例的分组与候选':'收起读出');
  updateProgress();
  const measures=el('measures');
  measures.replaceChildren();
  const label={A:'低熵 · 首次早',B:'高熵 · 首次早',C:'低熵 · 首次晚',D:'高熵 · 首次晚'}[a.cell];
  for(const s of [a.cell+'　'+label,'H '+entropy(a.H)+' nat','首次达标 '+a.depth+' 层','持续达标 '+a.stable_depth+' 层']){
    const span=document.createElement('span');span.textContent=s;measures.append(span)}
  const alt=i=>'候选 '+i+'　'+visible(a['alt'+i])+'　ID '+a['top'+i]+'　'+probability(a['p'+i]);
  text('alts',alt(1)+'\n'+alt(2)+'\n实际输出'+(a.token_id===a.top1?'为第一候选':a.token_id===a.top2?'为第二候选':'在前两名以外'));
  text('cut','高熵从 '+db.p80.toFixed(6)+' nat 起。JSD ≤ 0.5 bit 算达标，首次达标在第 31 层或之后算晚。标签不代表语义或难度。');
  el('spark').replaceChildren();
  a.js.forEach(d=>{const b=document.createElement('i');b.style.height=(100*d)+'%';el('spark').append(b)});
  text('values',a.js.map((d,i)=>'L'+String(i+1).padStart(2,'0')+' '+d.toFixed(4)).join('   '));
  text('rule',(a.budgeted?'短前缀池':'全序列池')+' · 分层候选数 '+a.stratum_n+' · '+(a.fallback?'本层缺样，已回退':'命中预定层')+'。低熵按 0.05、高熵按 0.70 nat 分段，首次早组再按是否转晚分层。');
}
function go(i){
  index=i;
  const a=cases(),t=current();
  el('jump').selectedIndex=i;el('prev').disabled=i===0;el('next').disabled=i+1===list.length;
  text('origin',a.qid+' · '+a.trace_id);text('question',t.question);text('prompt',t.prompt);
  text('final',t.answer.includes('</think>')?t.answer.slice(t.answer.lastIndexOf('</think>')+8):'未找到思考结束标记，请查看完整生成序列。');
  text('position','回答第 '+(a.pos+1).toLocaleString()+' 个 token · pos '+a.pos);
  text('token',visible(a.token));text('tokenId','ID '+a.token_id+' · UTF-8 '+a.token_bytes);
  text('warning',(a.spans?'此 token 只占某个字符的一部分，颜色覆盖该完整字符。准确边界见字节值。 ':'')+
    (t.utf8_loss?'原始序列包含无效 UTF-8 字节，按替代字符显示。':''));
  text('digest','样本 SHA-256　'+db.fingerprint+'　案例 '+a.case_id);
  el('reveal').hidden=true;text('show','揭示本例的分组与候选');
  for(const elem of document.querySelectorAll('details'))elem.open=false;
  view('context');loadNote();signal('');
}
function move(i){if(i<0||i>=list.length)return;go(i);window.scrollTo(0,0)}
function nextBlank(){
  for(let n=1;n<=list.length;n++){
    const j=(index+n)%list.length;
    if(!notes[list[j].case_id]?.labels.length){move(j);return}
  }
  signal('全部已标注。请导出后保存。');
}
function save(file,content,type){
  const url=URL.createObjectURL(new Blob([content],{type}));
  const a=document.createElement('a');a.href=url;a.download=file;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
}
function exportNotes(){
  const person=el('annotator').value.trim();
  const entries=list.map(c=>({case_id:c.case_id,trace_id:c.trace_id,pos:c.pos,token_id:c.token_id,note:notes[c.case_id]||null,
    revealed:!!seen[c.case_id],before_reveal:prior[c.case_id]||null}));
  const data={schema:1,source_sha256:db.fingerprint,annotator:person,entries};
  save('ABCD-annotations-'+(person||'anonymous').replace(/[^a-zA-Z0-9_-]/g,'_')+'.json',JSON.stringify(data,null,2),'application/json');
  changed=false;signal('已请求下载，请确认文件已保存。');
}
function validNote(n){
  return n===null||n&&Array.isArray(n.labels)&&n.labels.every(s=>names.includes(s))&&
    typeof n.comment==='string'&&['未评估','高','中','低'].includes(n.confidence);
}
async function importNotes(){
  const f=el('upload').files[0];if(!f)return;
  try{
    const x=JSON.parse(await f.text());
    if(x.schema!==1||x.source_sha256!==db.fingerprint||x.entries.length!==list.length)throw Error();
    const nn=obj(),ss=obj(),pp=obj();
    x.entries.forEach((item,i)=>{
      const id=list[i].case_id;
      if(id!==item.case_id||!validNote(item.note)||!validNote(item.before_reveal))throw Error();
      if(item.note)nn[id]=item.note;
      if(item.revealed){ss[id]=true;pp[id]=item.before_reveal}
    });
    if(changed&&!confirm('当前页面有未导出的标注。仍要覆盖吗？'))return;
    notes=nn;seen=ss;prior=pp;changed=false;el('annotator').value=x.annotator||'';
    go(index);signal('已载入标注。');
  }catch(e){signal('文件不匹配或已损坏，保留当前标注。')}
  finally{el('upload').value=''}
}
for(const name of names){
  const label=document.createElement('label'),c=document.createElement('input');
  c.type='checkbox';c.value=name;
  c.onchange=()=>{
    if(c.checked)for(const other of listInputs)if(other!==c&&(name==='无法判断'||other.value==='无法判断'))other.checked=false;
    record();
  };
  label.append(c,document.createTextNode(name));listInputs.push(c);el('tags').append(label);
}
list.forEach((c,i)=>el('jump').add(new Option('',i)));
text('brand',db.model+'　/　AIME 2024 + 2025　/　'+(db.regime==='primary'?'主档':'复核'));
text('scope',Object.keys(traces).length+' 道题，每题一条未截断轨迹，共 '+list.length+' 个真实思考位置。样本从两年题集内按题抽取，同一题可能多次出现。抽样种子 '+db.seed+'，未按答案正误筛选。');
el('jump').onchange=()=>move(el('jump').selectedIndex);el('prev').onclick=()=>move(index-1);el('next').onclick=()=>move(index+1);
el('todo').onclick=nextBlank;el('step').onchange=record;el('comment').oninput=record;el('confidence').onchange=record;el('annotator').oninput=()=>changed=true;
el('show').onclick=reveal;el('locate').onclick=scrollToToken;
['context','prefix','all'].forEach(v=>el(v).onclick=()=>view(v));
el('clear').onclick=()=>{delete notes[key()];changed=true;loadNote();signal('本例判断已清除。')};
el('submit').onclick=()=>{record();if(!notes[key()].labels.length){signal('至少选择一种判断。');return}nextBlank()};
el('save').onclick=()=>save(cases().trace_id+'-'+cases().pos+'-'+mode+'.txt',shown,'text/plain;charset=utf-8');
el('export').onclick=exportNotes;el('upload').onchange=importNotes;
window.addEventListener('beforeunload',e=>{if(changed){e.preventDefault();e.returnValue=''}});
const startCase=typeof location==='undefined'?0:Number(location.hash.slice(1))-1;
go(Number.isInteger(startCase)&&startCase>=0&&startCase<list.length?startCase:0);
</script>
</body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--check-tokenizers',action='store_true')
    parser.add_argument('--blind',type=Path)
    a=parser.parse_args()
    render(a.input,a.tokenizer,a.out,a.check_tokenizers,a.blind)


if __name__=='__main__':
    main()
