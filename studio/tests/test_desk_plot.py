"""Synthetic checks of the exact grouping and selection code in Compare edits."""

import json
import shutil
import subprocess
import unittest

from wsp_studio.desk import compare_page


_NODE = shutil.which("node")


@unittest.skipUnless(_NODE, "Node is only needed to exercise the inline plot code")
class EditPlot(unittest.TestCase):
    def evaluate(self, body):
        app = compare_page._APP
        plot = app[app.index("function effectGroups("):app.index("function focusEdit(")]
        source = ("'use strict';\n" + compare_page._CORE
                  + "\nconst demos=" + json.dumps(compare_page._DEMOS) + ";\n"
                  + "const output=(()=>{\n" + plot + body + "\n})();\n"
                  + "process.stdout.write(JSON.stringify(output));")
        proc = subprocess.run([_NODE, "-"], input=source, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_shared_points_never_pool_fixes_or_cancel_protected_losses(self):
        examples = self.evaluate("""
          return demos.map(d=>{
            const job=compareJob(d.labels,d.before,d.after);
            return [1,2,3].map(n=>effectGroups(job.edits,n));
          });
        """)
        split, passing = examples
        self.assertEqual(split[1], [
            {"net": 1, "broken": 0, "indices": [0, 1], "qualifies": False},
            {"net": 2, "broken": 1, "indices": [2], "qualifies": False},
        ])
        self.assertEqual([p["indices"] for p in passing[1]], [[0], [1], [2, 3]])
        for example, counts in ((split, [2, 0, 0]), (passing, [3, 2, 0])):
            self.assertEqual([sum(len(p["indices"]) for p in groups if p["qualifies"])
                              for groups in example], counts)

    def test_each_member_is_selectable_and_nearby_points_remain_distinct(self):
        result = self.evaluate("""
          const edits=Array.from({length:16},()=>({net:-4094,broken:0}));
          edits[3]={net:-4093,broken:0};
          edits[7]={net:-4094,broken:1};
          const groups=effectGroups(edits,1);
          return groups.map(g=>{
            let active=-1;
            return Array.from({length:g.indices.length+1},()=>active=nextMember(g.indices,active));
          });
        """)
        self.assertEqual(result, [[i for i in range(16) if i not in (3, 7)] + [0], [3, 3], [7, 7]])

    def test_plot_uses_real_coordinates_and_excludes_unreachable_thresholds(self):
        result = self.evaluate("""
          const d=demos[0], job=compareJob(d.labels,d.before,d.after), edit=2;
          const document={createElementNS:(_,kind)=>el(kind)};
          function el(kind,textContent,cls) {
            return {kind,textContent,cls,style:{},children:[],attrs:{},contains:()=>false,
              append(n){this.children.push(n);},replaceChildren(){this.children=[];},
              setAttribute(k,v){this.attrs[k]=v;}};
          }
          const nodes=new Map();
          function $(id){if(!nodes.has(id))nodes.set(id,el(id));return nodes.get(id);}
          const nameOf=i=>d.names[i], signed=n=>n>0?'+'+n:String(n);
          const pressed=(b,state)=>b.setAttribute('aria-pressed',state);
          let minimum;
          return [288,630].map(width=>{
            Object.assign($('effect'),{clientWidth:width,clientHeight:220});
            return [2,4096].map(n=>{
              minimum=n;effectPlot();
              const points=$('points').children, grid=$('grid').children;
              const ray=grid.find(e=>e.attrs.class==='qualifying');
              const x=points.map(p=>parseFloat(p.style.left));
              const y=points.map(p=>parseFloat(p.style.top));
              return [points.map(p=>p.kind),points.map(p=>p.attrs['aria-pressed']),
                      x[0]<x[1]&&y[0]>y[1],ray?[ray.attrs.x1===x[1],ray.attrs.y1===y[0]]:null];
            });
          });
        """)
        for reachable, impossible in result:
            self.assertEqual(reachable, [["button", "button"], [False, True], True, [True, True]])
            self.assertEqual(impossible, [["button", "button"], [False, True], True, None])


if __name__ == "__main__":
    unittest.main()
