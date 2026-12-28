"""A candidate must preserve assigned cases, including regressions and wrong-label changes."""
from itertools import product
import unittest

from wsp_studio.evidence import predictions, factorial


class TestPairedEvidence(unittest.TestCase):
    def test_silent_flip_and_invalid(self):
        groups = {"a":"forget","b":"retain","c":"retain","d":"retain","e":"retain"}
        gold = dict.fromkeys(groups,"east")
        before = dict(zip(groups,["west","north","east","east","south"],strict=True))
        after = dict(zip(groups,["north","east","west",None,"south"],strict=True))
        audit = predictions(groups,gold,before,after)
        self.assertEqual(audit["wrong_to_wrong_ids"],["a"])
        self.assertEqual(audit["changed_ids"],["a","b","c"])
        self.assertEqual(audit["counts"]["total"],{
            "n":5,"kept":0,"lost":1,"fixed":1,"missed":2,"invalid":1,"before_correct":2,"after_correct":1})
        self.assertEqual(audit["counts"]["groups"]["retain"]["n"],4)
        self.assertNotIn("east",str(audit))

    def test_coverage_and_identity(self):
        g = {"a":"control"}
        y = {"a":1}
        for v in ({},{"b":1},{"a":1,"b":2},{"a":True},{"a":1.0},{"a":"1"}):
            with self.assertRaises(ValueError):
                predictions(g,y,v,y)
        for k in ("","  ","\n","X"*97):
            with self.assertRaises(ValueError):
                predictions({k:"new"},{k:1},{k:1},{k:1})
        for table in ({"a":True},{"a":""},{"a":None}):
            with self.assertRaises(ValueError):
                predictions(g,table,table,table)
        with self.assertRaises(ValueError):
            predictions({},{},{},{})

    def test_every_pattern(self):
        assignments = {f"{i:04b}":row for i,row in enumerate(product([False,True],repeat=4))}
        g = dict.fromkeys(assignments,"primary")
        arms = [{k:row[i] for k,row in assignments.items()} for i in range(4)]
        report = factorial(g,*arms)
        self.assertEqual(report["patterns"],{k:[k] for k in g})
        self.assertEqual(report["counts"],dict.fromkeys(g,1))
        self.assertEqual(report["lost"],["1000","1010","1100","1110"])
        self.assertEqual(report["rescued"],{"left_only":["0101"],"right_only":["0011"],
                                            "either":["0111"],"joint_only":["0001"]})
        self.assertIsNone(report["mean_interaction"])

    def test_heterogeneous_margins(self):
        g = {"a":"target","b":"target"}
        yes = dict.fromkeys(g,True)
        no = dict.fromkeys(g,False)
        margins = [{"a":b,"b":v} for b,v in ((0,-1),(1,2),(2,2),(6,4))]
        x = factorial(g,no,no,yes,yes,margins=margins)
        self.assertEqual(x["counts"]["0011"],2)
        self.assertEqual(x["interaction"],{"a":3.,"b":-1.})
        self.assertEqual(x["mean_interaction"],1.)
        self.assertEqual(len(x["counts"]),16)

    def test_bad_intervention_inputs(self):
        g = {"a":"protected"}
        yes = {"a":True}
        for b in ({"a":None},{"a":1},{},{"x":True}):
            with self.assertRaises(ValueError):
                factorial(g,yes,b,yes,yes)
        for mm in ([],[yes]*4,[{"a":float("nan")}]*4,[{"a":float("inf")}]*4,[{"b":1.2}]*4):
            with self.assertRaises(ValueError):
                factorial(g,yes,yes,yes,yes,margins=mm)
