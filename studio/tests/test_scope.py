import itertools
import unittest

from wsp_studio import scope


def synthetic():
    return [dict(id=key, text='Please "stop" the order \u2603 ' + str(i%4),
                 label=("ask", "cancel")[i%2], date=f"2026-12-{10+i}", batch="batch 1",
                 source="City " + str(i//4), replaces="A" if i==6 else None)
            for i, key in enumerate("ABCDEFGH")]


class TestViews(unittest.TestCase):
    def test_packet_reconstruction(self):
        records = synthetic()
        request = 'Omit the copy "from the first city".'
        packets = [scope.render(list(reversed(records)), request, name) for name in scope.LAYOUTS]
        self.assertEqual(len(set(packets)), 3)
        for text in packets:
            self.assertEqual(scope.decode(text), (records,request))
        separate = scope.columns(records,"split")
        aligned = scope.columns(records,"aligned")
        self.assertEqual(separate[0],aligned[0])
        self.assertEqual(sorted(separate[1][1:]),aligned[1][1:])
        self.assertFalse(any(r[0]==key for r,key in zip(separate[1][1:],scope.IDS)))
        self.assertEqual(scope.decode(scope.render(records, request)), (records, request))

    def test_bad_input(self):
        rows = synthetic()
        for patch in (dict(id="B"),dict(id=""),dict(date="2026-12-44"), dict(text=" <think>"),
                      dict(text="hi\nok"),dict(replaces="H"),dict(answer=1)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                scope.render([dict(rows[0],**patch), *rows[1:]], "omit")
        for s in ("", [], "\ttest", "<|im_end|>", "x"*1025):
            with self.assertRaises(ValueError):
                scope.render(rows,s)
        with self.assertRaises(ValueError):
            scope.render(rows,"okay","fallback")
        raw = scope.render(rows,"okay","split")
        for bad in (raw.replace('["A",','["H",',1),raw.replace('["A",','["A",0,',1),
                    raw.replace('"id"','"x"'),raw[1:]):
            with self.assertRaises(ValueError):
                scope.decode(bad)

    def test_scope_is_an_atomic_selection(self):
        legal = ["?", "-"] + ["".join(v) for n in range(1,9) for v in itertools.combinations("ABCDEFGH",n)]
        self.assertEqual(sum(scope.valid(v) for v in legal),257)
        for bad in ("","AA","FC","K1","H ","−","?A", "A,B",None,True,[],{}):
            self.assertFalse(scope.valid(bad))
