import unittest
from wsp_studio import menu, forecast_lab
from wsp_studio.menu_actor import prompt


class Menu(unittest.TestCase):
    def setUp(self):
        self.job = forecast_lab.example()[0]
        self.base = [False]*3 + [True]*5
        self.entries = [dict(id=k,predicted=dict(hits=self.base.copy())) for k in menu.IDS]
        self.entries[1]["predicted"]["hits"][:2] = [True,True]
        self.entries[3]["predicted"]["hits"][:3] = [True]*3
        self.entries[5]["predicted"]["hits"] = [True]*7+[False]

    def test_costless_repeat_and_no_outcome_leak(self):
        raw = menu.render(self.job,"base",self.base,[],[])
        self.assertEqual(raw,menu.render(self.job,"repeat",self.base,self.entries,[]))
        text,allowed = raw
        self.assertNotIn("forecast",text)
        self.assertEqual(allowed,tuple("ABCDEFX"))
        for item in self.entries:
            item["actual"] = {"hits":"NOT_VISIBLE"}
        for arm in menu.ARMS:
            context,choices = menu.render(self.job,arm,self.base,self.entries,[])
            self.assertNotIn("NOT_VISIBLE",context)
            self.assertEqual(choices,allowed)
            prompt(context)

    def test_only_what_we_paid_for(self):
        a = menu.render(self.job,"targets",self.base,self.entries,[])[0]
        b = menu.render(self.job,"full",self.base,self.entries,[])[0]
        self.assertIn("F: 111\n",a)
        self.assertNotIn("11110",a)
        self.assertIn("F: 111 | 11110",b)
        self.assertEqual(menu.crossing(self.base,self.entries),["D","B"])
        h = [("B",[True]*8)]
        text,allowed = menu.render(self.job,"full",self.base,self.entries,h)
        self.assertIn("Eligible: yes",text)
        self.assertEqual(allowed,tuple("ACDEFSX"))
        h.append(("F",self.base))
        self.assertEqual(menu.allowed(h), ("S","X"))
        with self.assertRaises(ValueError):
            menu.allowed(h[:1]*2)
