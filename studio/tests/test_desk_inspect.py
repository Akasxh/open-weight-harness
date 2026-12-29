"""Synthetic in-memory checks. Node runs the browser scoring code without a browser."""

from base64 import b64encode
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from wsp_studio.desk import check_one, inspect_scores_page as page
from wsp_studio import impact, score_tables


_NODE = shutil.which("node")


def _run(body, value=None):
    script = ("'use strict';\n" + page._CORE +
              "\nconst input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));\n"
              "const result=(()=>{\n" + body + "\n})();process.stdout.write(JSON.stringify(result));")
    proc = subprocess.run([_NODE, "-e", script], input=json.dumps(value), text=True, check=True,
                          capture_output=True, timeout=20)
    return json.loads(proc.stdout)


@unittest.skipUnless(_NODE, "Node is needed only for executing the JavaScript in these tests")
class BrowserScoring(unittest.TestCase):
    def test_full_three_class_census_against_the_one_check_companion(self):
        vectors = list(product((-1,0,1), repeat=3))
        pairs = list(product(vectors, repeat=2))
        a,b = zip(*pairs)
        prior = "id,x,y,z\n" + "".join(f"i{i},{x},{y},{z}\n" for i,(x,y,z) in enumerate(a))
        post = "id,z,x,y\n" + "".join(f"i{i},{z},{x},{y}\n" for i,(x,y,z) in reversed(list(enumerate(b))))
        result = _run("""
            const pair=align(...input);
            const facts=pair.rows.map(r=>[r.before,r.after].map(s=>[s.winner,s.tie,s.margins]));
            const modes=['strict','winner'].map(m=>{
              const n=nominate(pair.rows,m);
              return [pair.rows.filter(r=>r[m]).map(r=>r.id),n.chosen.id,n.eligible];
            });
            return {facts,modes};
        """, [prior, post])
        for mode, outcome in zip(("strict","winner"), result["modes"], strict=True):
            eligible,best = check_one._nominate(impact,a,b,mode)
            self.assertEqual(outcome, [[f"i{i}" for i in eligible], f"i{best}", len(eligible)])
        for side, scores in enumerate((a,b)):
            expected = [impact.facts(scores, [label]*len(pairs)) for label in range(3)]
            for i, row in enumerate(result["facts"]):
                self.assertEqual(row[side], [expected[0]["winners"][i], expected[0]["ties"][i],
                                             [e["margins"][i] for e in expected]])

    def test_example_matches_score_tables_with_one_selected_id(self):
        with patch.object(Path,"mkdir"), patch.object(score_tables, "_write") as capture:
            score_tables.sample(Path("unused"))
        tables = {path.name:contents.decode() for (path,contents),_ in capture.call_args_list}
        self.assertEqual(page._EXAMPLE,(tables["before.csv"],tables["after.csv"]))
        result = _run("""
            const pair=align(...input);
            return ['strict','winner'].map(mode=>pair.names.map(label=>verify(pair,mode,label)));
        """, page._EXAMPLE)
        names = ["red","blue","green"]
        for responses,mode in zip(result, ("strict","winner"), strict=True):
            for i, row in enumerate(responses):
                self.assertEqual(row["id"], "1")
                self.assertEqual(row["loss"], i==0)
                self.assertEqual(row["unresolved"], 2 if mode=="strict" else 1)
                self.assertEqual(row["before"], check_one._facts(impact, [5,1,0], names, i, mode))
                self.assertEqual(row["after"], check_one._facts(impact, [2,5,0], names, i, mode))

    def test_ties_order_and_empty_shortlist(self):
        results = _run("""
            return input.map(csv=>{
              const {rows}=align(...csv);
              return ['strict','winner'].map(k=>{
                const n=nominate(rows,k);
                return [n.eligible,n.chosen&&n.chosen.id];
              });
            });
        """, [
            ["id,red,blue\n01,3,2\n", "id,blue,red\n01,3,3\n"],
            ["id,red,blue\n01,2,2\n", "id,blue,red\n01,3,1\n"],
            ["\ufeffid,a,b\r\nz,2,1\r\na,2,1\r\n", "id,b,a\na,7,1\nz,7,1"],
            ["id,a,b\n__proto__,0,0", "id,b,a\n__proto__,0,0"],
        ])
        self.assertEqual(results, [[[1,"01"],[0,None]], [[0,None],[1,"01"]],
                                   [[2,"z"],[2,"z"]], [[0,None],[0,None]]])

    def test_ties_list_exact_top_scores_and_keep_resolution_separate(self):
        body = page._TOP_SCORES + """
            const {names,rows}=align(...input);
            return rows.map(({after})=>[topText(names,after,false),topText(names,after,true)]);
        """
        result = _run(body, [
            "id,red,blue,green,01\n1,1,0,0,0\n2,1,0,0,0\n3,1,0,0,0\n4,1,0,0,0",
            "id,01,green,blue,red\n1,0,1,2,2\n2,-1,-1,-1,-2\n3,0,-0,0,0\n4,0,1,1.0000000000000002,1",
        ])
        self.assertEqual(result, [
            ["Tie · red 2, blue 2", "Tie · red 2, blue 2 (resolved to red)"],
            ["Tie · blue -1, green -1, 01 -1", "Tie · blue -1, green -1, 01 -1 (resolved to blue)"],
            ["Tie · red 0, blue 0, green 0 (+1 more)", "Tie · red 0, blue 0, green 0 (+1 more) (resolved to red)"],
            ["blue 1.0000000000000002"]*2,
        ])

    def test_numbers_follow_decimal_round_trip(self):
        values = ["0","-0","+.25","-2.","01.20e+2","5e-324","1.0000000000000002","1.7976931348623157e308",
                  "9007199254740993","1.00000000000000001","1e309","1e-999","-1e-324","NaN","-Infinity",
                  "0x01","2_00"," 3","3 ","",".","+","e12","1"*65]
        accepted = []
        for token in values:
            try:
                score_tables._score(token)
            except ValueError:
                accepted.append(False)
            else:
                accepted.append(True)
        self.assertEqual(_run("""
            return input.map(s=>{try{score(s,'Test');return true;}catch(e){if(!(e instanceof InputError)) throw e;return false;}});
        """, values), accepted)

    def test_reject_bad_or_misaligned_tables(self):
        good = "id,a,b\n01,1,2\n1,2,1"
        bad = [
            "", "id,a,b", "id,a\n01,1\n1,2", "id,a,a\n01,1,2\n1,2,1", "id,id,b\n01,1,2\n1,2,1",
            "id,a,c\n01,1,2\n1,2,1", "id,a,b\n01,1,2\n01,2,1", "id,a,b\n01,1,2\n2,2,1",
            "id,a,b\n01,1,2", "id,a,b\n01,1\n1,2,1", good+"\n\n", good+",3", good.replace("01",'"01"'),
            good.replace("01","Ω"), good.replace("01"," 01"), good.replace("01","<script>"),
            good.replace("01","x"*97), good.replace("01", ""), good.replace("\n","\r"),
            good.replace("1,2,1","1,1e308,-1e308"), good.replace("1,2,1","1,1e0001,2"),
        ]
        self.assertTrue(all(_run("""
            const [good,bad]=input;
            function fails(x,y) {try{align(x,y);return false;}catch(e){return e instanceof InputError;}}
            return bad.map(s=>fails(s,good)&&fails(good,s));
        """, [good, bad])))

    def test_delayed_reads_cannot_republish_cleared_or_replaced_data(self):
        # Run the shipped file handlers with synthetic byte buffers and minimal
        # status elements. Observe the boundary where the UI accepts a pair.
        handlers = page._APP.split("function activate(data,demo)")[0].replace("/*EXAMPLE*/", "[]")
        script = page._CORE + handlers + """
            const nodes=new Map();
            const document={getElementById(key){
              if(!nodes.has(key)) nodes.set(key,{
                classList:{toggle(){},remove(){}},setAttribute(){},replaceChildren(){},tBodies:[{replaceChildren(){}}]
              });
              return nodes.get(key);
            }};
            const accepted=[];
            function activate(value) { accepted.push(value.rows[0].before.scores[0]); }
            const raw=x=>new TextEncoder().encode('id,a,b\\n01,'+x+',1');
            const file=x=>({size:raw(x).length,arrayBuffer:async()=>raw(x).buffer});
            async function race() {
              let finish;
              const slow={size:raw(2).length,arrayBuffer:()=>new Promise(resolve=>{finish=resolve;})};
              const beforeName=['private','before.csv'].join(String.fromCharCode(92));
              stage('before',[{...slow,name:beforeName}]);
              if(!$('example').hidden) throw Error('sample can replace staged data');
              stage('after',[{...file(0),name:'/private/after.csv'}]);
              if(!$('filenames').hidden||$('before-name').textContent) throw Error('name shown by default');
              showNames(true);
              if($('before-name').textContent!=='before.csv'||$('after-name').textContent!=='after.csv') {
                throw Error('incorrect basenames');
              }
              const first=compare();
              if(!$('filenames').hidden||$('after-name').textContent) throw Error('name remained at compare');
              clearAll();
              if($('example').hidden) throw Error('sample unavailable after clear');
              finish(raw(2).buffer);
              await first;
              if(ready()||accepted.length||!$('results').hidden) throw Error('clear lost the race');
              stage('before',[{...file(3),name:'scores.csv'}]);
              stage('after',[{...file(1),name:'scores.csv'}]);
              showNames(true);
              if($('same-name').hidden) throw Error('missing identical-name warning');
              stage('before',[slow]);
              stage('after',[file(0)]);
              if(!$('filenames').hidden||$('before-name').textContent) throw Error('name remained on replace');
              const second=compare();
              stage('before',[file(5)]);
              await compare();
              finish(raw(2).buffer);
              await second;
              if(accepted.join()!=='5') throw Error('replacement lost the race');
              stage('before',[file('NaN')]);
              await compare();
              if(!$('results').hidden||$('error').hidden||accepted.length!==1) throw Error('bad row accepted');
            }
            race().catch(()=>{process.exitCode=1;});
        """
        subprocess.run([_NODE, "-e", script], text=True, check=True, capture_output=True, timeout=10)

    def test_size_and_score_count_limits(self):
        self.assertEqual(_run("""
            function test(n,c) {
              const head='id,'+Array.from({length:c},(_,i)=>'x'+i).join(',');
              const raw=head+'\\n'+Array.from({length:n},(_,i)=>i+',1'.repeat(c)).join('\\n');
              try {return table(raw,'Before').data.size;} catch(e) {if(!(e instanceof InputError)) throw e; return 0;}
            }
            let tooBig=false;
            try {table('x'.repeat(MAX_BYTES+1),'Before');} catch(e) {tooBig=e instanceof InputError;}
            return [test(4096,32),test(4096,33),test(4097,2),test(1,128),test(1,129),tooBig];
        """), [4096,0,0,1,0,True])


class ScoreInspector(unittest.TestCase):
    def test_standalone_csp_and_no_persistence(self):
        html = page.render()
        self.assertEqual(html, page.render())
        self.assertEqual(re.findall(r'href="([^"]+)"', html), ["Start.html","Compare-edits.html"])
        self.assertNotRegex(html, r"https?://|unsafe-inline|fetch\(|innerHTML|localStorage|indexedDB|sessionStorage|"
                                  r"sendBeacon|XMLHttpRequest|document\.cookie|location\.|history\.|\.runs/|/\*[A-Z]+\*/")
        for name in ("default-src","connect-src","base-uri","form-action"):
            self.assertIn(name+" 'none'", html)
        for tag in ("style","script"):
            block, = re.findall(fr"<{tag}>(.*?)</{tag}>",html,re.S)
            pin = b64encode(sha256(block.encode()).digest()).decode()
            self.assertIn(tag+"-src 'sha256-"+pin+"'",html)
            if _NODE and tag == "script":
                subprocess.run([_NODE,"--check"], input=block, text=True, capture_output=True, check=True, timeout=10)
        ids = re.findall(r'\bid="([\w-]+)"',html)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertLessEqual(set(re.findall(r"\$\('([\w-]+)'\)",html)),set(ids))

    def test_write_exclusive_without_disk(self):
        with patch.object(Path,"open") as opened:
            self.assertEqual(page.write(Path("kit")),Path("kit/Inspect-scores.html"))
            opened.assert_called_once_with("x",encoding="utf-8",newline="\n")
            opened.return_value.__enter__.return_value.write.assert_called_once_with(page.render())
            opened.side_effect = FileExistsError
            with self.assertRaises(FileExistsError):
                page.write(Path("kit"))


if __name__ == "__main__":
    unittest.main()
