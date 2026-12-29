"""Check the actual inspector's paired score and margin scales without a browser."""

import json
import shutil
import subprocess
import unittest

from wsp_studio.desk import inspect_scores_page as page


_NODE = shutil.which("node")


@unittest.skipUnless(_NODE, "Node runs the inspector's standalone plot arithmetic")
class InspectorPlot(unittest.TestCase):
    def plot(self, before, after, margins):
        # Use the page's own alignment and margin logic. Stop before DOM setup.
        functions = page._APP.split("function chart()")[0].replace("/*EXAMPLE*/", "[]")
        script = page._CORE + functions + """
            const [before,after,useMargins]=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
            const {rows:[row]}=align(before,after);
            const key=useMargins?'margins':'scores';
            const left=row.before[key], right=row.after[key];
            const {low,high,position}=domain(left,right,useMargins);
            process.stdout.write(JSON.stringify([low,high,left.map(position),right.map(position)]));
        """
        result = subprocess.run(
            [_NODE, "-e", script], input=json.dumps([before, after, margins]),
            text=True, capture_output=True, check=True, timeout=10,
        )
        return json.loads(result.stdout)

    def test_shuffled_classes_share_bounds_and_tied_leaders_meet_at_zero(self):
        before = "id,a,b,c\np,4,2,0"
        after = "id,c,b,a\np,0,3,3"
        self.assertEqual(self.plot(before, after, False),
                         [0, 4, ["100%", "50%", "0%"], ["75%", "75%", "0%"]])
        self.assertEqual(self.plot(before, after, True),
                         [-4, 4, ["75%", "25%", "0%"], ["50%", "50%", "12.5%"]])

    def test_constant_scores_and_zero_margins_stay_centered(self):
        same = "id,a,b\nx,-2,-2"
        for use_margins, bound in ((False, -2), (True, 0)):
            self.assertEqual(self.plot(same, same, use_margins),
                             [bound, bound, ["50%", "50%"], ["50%", "50%"]])

    def test_finite_extremes_with_an_overflowing_joint_range(self):
        before = "id,a,b\nx,-1e308,0"
        after = "id,a,b\nx,0,1e308"
        self.assertEqual(self.plot(before, after, False),
                         [-1e308, 1e308, ["0%", "50%"], ["50%", "100%"]])
        self.assertEqual(self.plot(before, after, True),
                         [-1e308, 1e308, ["0%", "100%"], ["0%", "100%"]])
