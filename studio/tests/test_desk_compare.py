"""Synthetic local checks of the shipped Compare-edits JavaScript and its CLI export."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from wsp_studio.desk import compare_page as page, inspect_scores_page, panel


_NODE = shutil.which("node")
_ELEMENTS = """
    const elements=new Map();
    const document={getElementById(id){
      if(!elements.has(id))elements.set(id,{
        classList:{toggle(){},remove(){}},setAttribute(){},removeAttribute(){},replaceChildren(){},
        tBodies:[{replaceChildren(){}}],tHead:{replaceChildren(){}}
      });
      return elements.get(id);
    }};
"""


def _run(body, data=None):
    source = ("'use strict';\n" + page._CORE +
              "\nconst input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));\n"
              "async function run(){\n" + body + "\n}\n"
              "run().then(result=>process.stdout.write(JSON.stringify(result)));")
    proc = subprocess.run([_NODE, "-e", source], input=json.dumps(data), text=True, capture_output=True,
                          check=True, timeout=30)
    return json.loads(proc.stdout)


@unittest.skipUnless(_NODE, "Node needed for the browser arithmetic")
class SingleEdit(unittest.TestCase):
    def test_examples_check_against_cli_without_pooling(self):
        results = _run("""
          return input.map(d=>{
            const j=compareJob(d.labels,d.before,d.after);
            return {edits:j.edits,tests:[1,2,3].map(n=>[assess(j,n),exportPanel(j,n)])};
          });
        """,page._DEMOS)
        for result in results:
            for minimum,(score,text) in enumerate(result["tests"],1):
                record = panel.loads(text.encode())
                self.assertEqual(record["min_gain"],minimum)
                self.assertEqual(record["rivals"], {"hold":{"hits":[], "margin":1}})
                self.assertFalse(record["sign_test"])
                audited = panel.audit(record, details=True)
                self.assertEqual(audited["verdict"], "OPEN" if score["eligible"] else "BLOCKED")
                detail = audited["details"]["job"]
                self.assertEqual(detail["vacuous_protection"],score["vacuous"])
                self.assertEqual(detail["parent_target_misses"],score["capacity"])
                for e in result["edits"]:
                    check = detail["actions"][e["key"]]
                    self.assertEqual((check["net"],check["qualifies"]), (e["net"],e in score["eligible"]))
                    for x,y in (("gained","target_gains"),("lost","target_losses"),
                                ("broken","protected_losses"),("protectedGains","protected_gains")):
                        self.assertEqual(e[x], len(check[y]))
        split, positive = results
        self.assertEqual([len(r["eligible"]) for r,_ in split["tests"]], [2,0,0])
        self.assertEqual([e["net"] for e in split["edits"]], [1,1,2])
        self.assertEqual(split["tests"][1][0]["best"],1)
        self.assertEqual(split["edits"][2]["ties"],1)
        tie = split["edits"][2]["after"][2]
        self.assertEqual((tie["winner"],tie["margin"],tie["hit"]), (0,0,False))
        self.assertEqual([e["key"] for e in positive["tests"][1][0]["eligible"]], ["edit03","edit04"])
        self.assertEqual(positive["edits"][0]["lost"], 1)
        self.assertEqual(positive["edits"][1]["protectedGains"], 1)
        self.assertEqual(positive["edits"][1]["broken"], 1)

    def test_verdict_cell_shows_tied_scores_and_accessible_remainder(self):
        body = inspect_scores_page._TOP_SCORES + """
          function el(tag,text='',cls='') {
            return {tag,text,cls,children:[],attrs:{},
              append(...values){this.children.push(...values);},
              setAttribute(k,v){this.attrs[k]=v;},
              get textContent(){return this.text+this.children.map(n=>n.textContent??n).join('');}};
          }
          const j=compareJob(input.labels,input.before,input.after);
          const before=topCell(j.names,j.rows[2].before);
          const after=topCell(j.names,j.edits[2].after[2]);
          const names=Array.from({length:128},(_,i)=>String(i).padStart(96,'x'));
          const long=topCell(names,result(snapshot(names.map(()=>-1.25)),0));
          const [heading,preview,details]=long.children, [summary,list]=details.children;
          return [before.textContent,after.textContent,heading.textContent,preview.tabIndex,
                  summary.textContent,list.tabIndex,list.attrs.role,list.textContent.split('\\n')];
        """
        result = _run(body, page._DEMOS[0])
        self.assertEqual(result[:-1], [
            "red 3","Tie · red 2, blue 2","Tie · 128 classes at -1.25",0,"125 more",0,"region",
        ])
        self.assertEqual(result[-1], [str(i).rjust(96,"x")+" -1.25" for i in range(3,128)])

    def test_exact_ids_and_vacuous_protection(self):
        source = ["\ufeffid,group,label\r\n1,target,b\r\n01,protected,a\r\n__proto__,target,a\r\nconstructor,protected,a",
                  "id,a,b\n01,1,1\n1,2,0\nconstructor,1,3\n__proto__,1,2",
                  ["id,b,a\n__proto__,1,4\n1,2,1\nconstructor,2,2\n01,1,0"]]
        answer = _run("""
          const j=compareJob(...input);
          return {test:assess(j,2),out:exportPanel(j,2)};
        """,source)
        self.assertTrue(answer["test"]["vacuous"])
        result = panel.loads(answer["out"].encode())
        self.assertEqual(result["jobs"]["job"]["actions"]["edit01"],
                         {"1":1,"01":0,"__proto__":1,"constructor":0})
        self.assertEqual(panel.audit(result)["vacuous_protection_jobs"],1)
        self.assertEqual(panel.audit(result)["verdict"],"OPEN")

    def test_reject_every_malformed_input_including_last_edit(self):
        good = page._DEMOS[0]
        labels, prior, later = good["labels"], good["before"], good["after"][0]
        wrong_labels = ["", "id,group,label", "id,group,label\na,target,red", labels+"\n",
                        "\ufeff\ufeff"+labels, labels.replace("id,", "ID,"),
                        labels.replace("protected","target"), labels.replace("target","protected"),
                        labels.replace("target", "hold"), labels.replace("t1", "t2"),
                        labels.replace("t1","01"), labels.replace("t1", "t1,extra"),
                        labels.replace("red","unknown"), labels.replace("red", "RED"),
                        labels.replace("blue", " blue"), labels.replace("blue", '"blue"'),
                        labels.replace("t1","x"*97), labels.replace("t1","<>"), labels.replace("t1","Ω")]
        cases = [[v,prior,[later]] for v in wrong_labels]
        cases.extend([[labels,prior,[]], [labels,prior,[later]*17], [labels,prior.replace("red","other"),[later]]])
        for invalid in ("",later.replace("t1","t2"),later.replace("t1","t3"),later.replace("blue","green"),
                        later.replace("4,2","NaN,2"),later.replace("4,2","1e308,-1e308"),
                        later.replace("4,2","1.000000000000000001,2")):
            cases.append([labels,prior,[later,invalid]])
        rejected = _run("""
          return input.map(args=>{
            try {compareJob(...args);return false;} catch(e){return e instanceof InputError;}
          });
        """,cases)
        self.assertEqual(rejected, [True]*len(cases))

    def test_threshold_and_maximum_export(self):
        bounds = _run("""
          return input.map(s=>{try{return threshold(s);}catch(e){return e instanceof InputError?null:false;}});
        """,["","0","-1","2.0","1e2","4097"," 2","1","4096"])
        self.assertEqual(bounds,[None]*7+[1,4096])
        result = _run("""
          const ids=Array.from({length:4096},(_,i)=>String(i).padStart(96,'a'));
          const labels='id,group,label\\n'+ids.map((id,i)=>id+(i?',target,a':',protected,b')).join('\\n');
          const prior='id,a,b\\n'+ids.map(id=>id+',0,1').join('\\n');
          const later='id,a,b\\n'+ids.map((id,i)=>id+(i?',1,0':',0,1')).join('\\n');
          const job=compareJob(labels,prior,Array(16).fill(later));
          const text=exportPanel(job,4095);
          return [text.length,assess(job,4095).eligible.length,assess(job,4096).eligible.length];
        """)
        self.assertLessEqual(result[0], panel.MAX_BYTES)
        self.assertEqual(result[1:], [16,0])

    def test_example_status_and_tie_scope_after_threshold_changes(self):
        handlers = page._APP.split("function menu()")[0].replace("/*DEMOS*/", "input")
        body = handlers + _ELEMENTS + """
          function menu(){}
          function resetFilter(){}
          loadDemo(1);
          const states=['2','1','3'].map(n=>{
            $('min-gain').value=n;changeThreshold();
            return [$('status').textContent,$('total').textContent,$('verdict').textContent,$('why').textContent];
          });
          const d=demos[0], j=compareJob(d.labels,d.before.replace('t1,1,2','t1,2,2'),d.after);
          return [states,j.rows[0].before.tie,j.edits.map(e=>e.ties)];
        """
        states, prior_tie, ties = _run(body, page._DEMOS)
        for state, count, minimum in zip(states, [2, 3, 0], [2, 1, 3]):
            self.assertEqual(state[0], "Synthetic data · 5 cases")
            self.assertEqual(state[1], f"Minimum net gain +{minimum}")
            self.assertEqual(state[2], f"{count} of 4 qualify")
        self.assertIn("Trade, Careful, Backup", states[1][3])
        self.assertNotIn("Trade, Careful, Backup", states[2][3])
        self.assertTrue(prior_tie)
        self.assertEqual(ties, [0, 0, 1])
        self.assertIn("'After ties'", page._APP)

    def test_files_and_examples_are_separate(self):
        handlers = page._APP.split("function menu()")[0].replace("/*DEMOS*/", "input")
        body = handlers + _ELEMENTS + """
          function menu(){}
          function resetFilter(){}
          function snapshot(){
            return [$('uploads').hidden,$('change').hidden,$('examples').hidden,!!job];
          }
          clearAll();
          const states=[snapshot()];
          stage('labels',[{size:40}]);
          loadDemo(0);
          states.push(snapshot());
          clearAll();
          loadDemo(0);
          states.push(snapshot());
          clearAll();
          states.push(snapshot());
          return states;
        """
        self.assertEqual(_run(body, page._DEMOS), [
            [False, True, False, False],
            [False, True, True, False],
            [True, False, False, True],
            [False, True, False, False],
        ])

    def test_clear_and_replacement_cancel_pending_reads(self):
        handlers = page._APP.split("function loadDemo(i)")[0].replace("/*DEMOS*/","[]")
        body = handlers + _ELEMENTS + """
          const accepted=[];
          function activate(result){accepted.push(result.edits[0].key);}
          function file(text){
            const bytes=new TextEncoder().encode(text);
            return {name:'private.csv',size:bytes.length,arrayBuffer:async()=>bytes.buffer};
          }
          const label=file(input.labels), baseline=file(input.before), after=file(input.after[0]);
          for(const reset of [true,false]){
            stage('labels',[label]);stage('before',[baseline]);
            let release;
            const slow={...after,arrayBuffer:()=>new Promise(done=>{release=done;})};
            stage('after',[after,slow]);
            const task=compare();
            await new Promise(done=>setImmediate(done));
            if(reset)clearAll();
            else {stage('after',[after]);await compare();}
            release(await after.arrayBuffer());await task;
            if(reset && (ready()||accepted.length||!$('results').hidden))throw Error('clear lost');
          }
          stage('after',[after,file('invalid')]);await compare();
          return [accepted,$('error').hidden,$('results').hidden];
        """
        self.assertEqual(_run(body,page._DEMOS[0]), [["edit01"],False,True])


class ComparePage(unittest.TestCase):
    def test_csp_static_links_private_boundary(self):
        page_text = page.render()
        self.assertEqual(page_text, page.render())
        self.assertIn(inspect_scores_page._CORE,page_text)
        self.assertEqual(re.findall(r'href="([^"]+)"',page_text), ["Start.html","Inspect-scores.html"])
        self.assertNotRegex(page_text, r"https?://|unsafe-inline|fetch\(|innerHTML|localStorage|indexedDB|sessionStorage|"
                            r"sendBeacon|XMLHttpRequest|document\.cookie|location\.|history\.|\.runs/|/\*[A-Z]+\*/")
        self.assertIn("link.download='owh-panel-1.json'",page_text)
        for name in ("default-src","connect-src","base-uri","form-action"):
            self.assertIn(name+" 'none'",page_text)
        for tag in ("style","script"):
            block, = re.findall(fr"<{tag}>(.*?)</{tag}>",page_text,re.S)
            digest = b64encode(sha256(block.encode()).digest()).decode("ascii")
            self.assertIn(tag+"-src 'sha256-"+digest+"'",page_text)
            if tag=="script" and _NODE:
                subprocess.run([_NODE,"--check"],input=block,text=True,capture_output=True,check=True,timeout=10)
        ids = re.findall(r'\bid="([\w-]+)"',page_text)
        self.assertEqual(len(set(ids)),len(ids))
        self.assertLessEqual(set(re.findall(r"\$\('([\w-]+)'\)",page_text)),set(ids))

    def test_exclusive_output(self):
        with patch.object(Path,"open") as opened:
            self.assertEqual(page.write(Path("kit")),Path("kit/Compare-edits.html"))
            opened.assert_called_once_with("x",encoding="utf-8",newline="\n")
            opened.return_value.__enter__.return_value.write.assert_called_once_with(page.render())
            opened.side_effect=FileExistsError
            with self.assertRaises(FileExistsError):
                page.write(Path("kit"))


if __name__ == "__main__":
    unittest.main()
