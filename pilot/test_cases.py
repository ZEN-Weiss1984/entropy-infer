"""Run with python -B -m unittest discover -s pilot -p test_cases.py.

Fixtures are ephemeral and never substituted for real cases in the reader.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import cases
import render_cases as rc


def put(path, value):
    if isinstance(value, list):
        body = ''.join(json.dumps(s)+'\n' for s in value)
    else:
        body = json.dumps(value)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(body,encoding='utf8')


def fake_tokenizer():
    return dict(model=dict(type='BPE', vocab={'a':0,'b':1,'c':2,'d':3,
                'Ġ':4,'ã':5,'Ģ':6,'Ĥ':7}),
                added_tokens=[dict(id=8,content='</think>'),dict(id=9,content='</script>')],
                decoder=dict(type='ByteLevel'))


def sample_files(folder):
    import numpy as np
    root=folder/'runs/primary'
    (root/'traces').mkdir(parents=True)
    quant=folder/'tokenizer.json'
    put(quant,fake_tokenizer())
    seq,questions=[],[]
    for yr in ('aime24','aime25'):
        qid=yr+'-x'
        questions.append(dict(problem='Fake <script> only in temporary unit test',qid=qid,dataset=yr))
        tid=qid+'-00'
        n=96
        r=dict(trace_id=tid,qid=qid,dataset=yr,regime='primary',truncated=False,correct=True,
               prompt_ids=[0,1,4],tokens=[2,3,4,0]*23+[8,4,2,9])
        seq.append(dict(trace_id=tid,qid=qid,dataset=yr,tokens=n,valid=n-4,correct=True,truncated=False))
        raw=root/'raw'/(tid+'.json')
        put(raw,r)
        mask=np.arange(n)<n-4
        js=np.zeros((n,36),dtype=np.float32)
        for i in range(n):
            js[i,:(20 if i%4<2 else 32)]=.7
            if i%16>=8:
                js[i,30]=.81
        low,high=.012,.61
        np.savez_compressed(root/'traces'/(tid+'.npz'),trace_id=tid,qid=qid,dataset=yr,
                            raw_sha256=cases.sha(raw),truncated=False,
                            pos=np.arange(n,dtype=np.int32),valid=mask,eligible=mask,
                            H=np.array([low,high,low,high,.08,1.17,.08,1.17]*(n//8)),
                            p1=np.full(n,.6),p2=np.full(n,.25),kind=np.full(n,'letter',dtype='<U8'),
                            top1=np.zeros(n,dtype=np.int32),top2=np.ones(n,dtype=np.int64),
                            tail_cos=np.full(n,.13),tail_js=np.full(n,.25),js=js)
    put(root/'analysis/sequences.jsonl',seq)
    put(root/'analysis/thresholds.json',dict(deep_from=31,js_bits=.5,p80=.52))
    qpath=folder/'data/questions.jsonl'
    put(qpath,questions)
    put(root.parent/'experiment.json',dict(data=cases.sha(qpath),model='Synthetic test only',
        files={'tokenizer.json':[0,cases.sha(quant)]}))
    return root,quant


NODE_MOCK=r"""
const vm=require('node:vm'), assert=require('node:assert');
const src=require('node:fs').readFileSync(0,'utf8');
const s=src.split('<script>')[1].split('</script>')[0];
function element(){return {
  children:[],options:[],value:'',textContent:'',checked:false,hidden:false,clientHeight:400,
  append(...n){this.children.push(...n)},
  add(x){this.options.push(x)},
  replaceChildren(){this.children=[]},
  remove(){},click(){},setAttribute(k,v){this[k]=v},
  getBoundingClientRect(){return {top:0}},
  style:{}
}}
const ids={},id=k=>ids[k];
for(const m of src.matchAll(/id="([^"]+)"/g))ids[m[1]]=element();
id('dataset').textContent=src.split('id="dataset">')[1].split('</script>')[0];
const db=JSON.parse(id('dataset').textContent);
const doc={
 body:element(),getElementById:id,createElement:element,createTextNode:text=>({textContent:text}),
 querySelectorAll:()=>[]
};
let dl;
const env={document:doc,Option:function(a,b){this.value=b},Blob,
  window:{scrollTo(){},addEventListener(){}},requestAnimationFrame:cb=>cb(),confirm:()=>true,
  URL:{createObjectURL:b=>{dl=b;return 'local-file'},revokeObjectURL(){}},setTimeout(){}};
vm.runInNewContext(s,env);
for(let i=0;i<db.cases.length;i++){
 const c=db.cases[i],tr=db.traces[c.trace_id];
 assert(id('reveal').hidden);
 id('all').onclick();
 const blocks=id('text').children;
 assert.strictEqual(blocks.map(x=>x.textContent).join(''),tr.answer);
 if(!c.spans)assert.strictEqual(blocks[1].textContent,c.token);
 id('prefix').onclick();
 assert.strictEqual(id('text').textContent,tr.prompt+(c.prefix_fragment??tr.answer.slice(0,c.start)));
 id('context').onclick();
 const checkbox=id('tags').children[0].children[0];checkbox.checked=true;checkbox.onchange();
 id('show').onclick();assert(!id('reveal').hidden);
 assert(id('measures').children[0].textContent.startsWith(c.cell));
 assert.strictEqual(id('spark').children.length,36);
 id('submit').onclick();
}
id('annotator').value='testR1';id('export').onclick();
(async()=>{
 const exported=JSON.parse(await dl.text());
 assert.strictEqual(exported.entries.length,db.cases.length);
 assert(exported.entries.every(e=>e.revealed&&e.before_reveal.labels.length===1));
 id('clear').onclick();
 id('upload').files=[dl];await id('upload').onchange();
 assert(id('status').textContent.includes('已载入'));
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def js_check(test,s):
    if shutil.which('node'):
        run=subprocess.run(['node','-e',NODE_MOCK],input=s.encode('utf8'),capture_output=True)
        test.assertEqual(run.returncode,0,run.stderr.decode('utf8','replace'))


class ByteChecks(unittest.TestCase):
    def test_codepoint(self):
        tok=rc.ByteTokens(json.dumps(fake_tokenizer()))
        self.assertEqual(tok.join([5,6,7]),'。'.encode())
        buf='😀。'.encode()
        self.assertEqual(rc.boundaries(buf,5,6,'😀。'),(2,3,True))
        self.assertEqual(rc.boundaries(buf,0,4,'😀。'),(0,2,False))
        self.assertEqual(tok.join([0,4,9]),b'a </script>')

    def test_existing_output_when_available(self):
        root=Path(__file__).resolve().parent.parent
        sample=root/'results/pilot/cases.json'
        tokfile=root/'experiment/models/Qwen3-8B/tokenizer.json'
        if not tokfile.exists():
            html=(root/'docs/ABCD-64-cases.html').read_text(encoding='utf8')
            js_check(self,html)
            obj=json.loads(html.split('id="dataset">')[1].split('</script>')[0])
            self.assertEqual(obj["fingerprint"],hashlib.sha256(sample.read_bytes()).hexdigest())
            raw=cases.read(sample)
            self.assertEqual(len(obj["cases"]),64)
            for x in obj["cases"]:
                self.assertEqual(x["token_id"],raw["traces"][x["trace_id"]]["response_ids"][x["pos"]])
            return
        with tempfile.TemporaryDirectory() as d:
            page=Path(d)/'verified.html'
            rc.render(sample,tokfile,page,strict=bool(importlib.util.find_spec('tokenizers')))
            html=page.read_text(encoding='utf8')
            js_check(self,html)
            obj=json.loads(html.split('id="dataset">')[1].split('</script>')[0])
            raw=cases.read(sample)
            tok=rc.ByteTokens(tokfile.read_bytes())
            for x in obj['cases']:
                t=raw['traces'][x['trace_id']]
                shown=obj['traces'][x['trace_id']]['answer'].encode('utf-16-le')
                prefix=shown[:x['start']*2].decode('utf-16-le')
                if not x['spans']:
                    self.assertEqual(prefix,tok.join(t['response_ids'][:x['pos']]).decode('utf8','replace'))
                    self.assertEqual(x['token'],tok.show(t['response_ids'][x['pos']]))
                self.assertFalse('correct' in t or 'reward' in t)


@unittest.skipUnless(importlib.util.find_spec('numpy'),'NumPy is only used to fabricate fixtures')
class ExtractionTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.root,self.tokfile=sample_files(self.folder)

    def test_sampling_balance_mask_and_label_independence(self):
        obj=cases.extract(self.root,per_year=1)
        self.assertEqual(len(obj['cases']),16)
        self.assertTrue(all(not x['fallback'] for x in obj['cases']))
        self.assertTrue(any(x['token_id']!=x['top1'] for x in obj['cases']))
        for tid in obj['traces']:
            group=[a for a in obj['cases'] if a['trace_id']==tid]
            self.assertEqual(sorted(a['cell'] for a in group if a['budgeted']),list('ABCD'))
            self.assertEqual(len(set(a['pos'] for a in group)),8)
        file=self.root/'analysis/sequences.jsonl'
        seq=list(map(json.loads,file.read_bytes().splitlines()))
        put(file,[dict(row,correct=False) for row in reversed(seq)])
        self.assertEqual(obj,cases.extract(self.root,per_year=1))
        first=next(iter((self.root/'raw').glob('*.json')))
        first.write_bytes(first.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'raw_sha256'):
            cases.extract(self.root,per_year=1)

    def test_integrity_escaping_and_navigation(self):
        obj=cases.extract(self.root,per_year=1)
        path=self.folder/'cases.json'
        page=self.folder/'test.html'
        put(path,obj)
        rc.render(path,self.tokfile,page)
        s=page.read_text(encoding='utf8')
        self.assertEqual(s.count('</script>'),2)
        js_check(self,s)
        obj['cases'][0]['token_id']+=1
        put(path,obj)
        with self.assertRaisesRegex(ValueError,'actual sampled'):
            rc.render(path,self.tokfile,page)
        self.tokfile.write_bytes(self.tokfile.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'tokenizer'):
            rc.render(path,self.tokfile,page)


if __name__=='__main__':
    unittest.main()
