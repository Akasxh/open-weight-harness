"""Public scorecard arithmetic on synthetic booleans and signed margins."""

from copy import deepcopy
import json
import unittest

from wsp_studio.write_score import WRITES, score


def _obs(mask):
    hits = [x == "1" for x in mask]
    return dict(hits=hits, margins=[1. if hit else -1. for hit in hits], ties=[False] * 8)


def _job(i, initial="00011111"):
    return dict(id=f"j{i:03d}", conflicts=[], parent=dict(fit=_obs(initial), transfer=_obs(initial)),
                writes=[dict(id=name, status="absent", relative=None, sides={}) for name in WRITES])


def _write(job, name="guarded", fit="11011111", transfer="11011111"):
    entry = job["writes"][WRITES.index(name)]
    entry.update(status="verified", relative=.1)
    for part, mask in (("fit", fit), ("transfer", transfer)):
        before = job["parent"][part]["hits"]
        after = _obs(mask)
        entry["sides"][part] = dict(
            actual=after, forecast=deepcopy(after), exposure=[-.25] * 8,
            changed=[a != b for a, b in zip(before, after["hits"], strict=True)])
    return entry


class WriteScoreTests(unittest.TestCase):
    def test_unavailable_slots_and_matched_span_differences(self):
        jobs = [_job(0, "10011111"), _job(1), _job(2), _job(3)]
        first = _write(jobs[0], fit="11111111", transfer="11111111")
        first["sides"]["fit"]["forecast"] = _obs("01111111")  # loss of an existing target
        _write(jobs[0], "span", fit="11111111", transfer="11011111")
        _write(jobs[1], "span")
        jobs[2]["writes"][WRITES.index("guarded")].update(status="over_cap", relative=.100001)
        last = _write(jobs[3], fit="11001111")
        last["sides"]["fit"]["forecast"] = _obs("11011111")
        last["sides"]["fit"]["changed"][2] = True  # still incorrect but a different winner
        _write(jobs[3], "span", fit="00011111", transfer="00011111")
        raw = deepcopy(jobs)
        result = score({"jobs": jobs})
        self.assertEqual(raw, jobs)
        self.assertEqual(result["jobs"], 4)
        self.assertEqual(result["slots"], 32)
        self.assertEqual(result["counts"]["statuses"], dict(verified=5, over_cap=1, absent=26))
        self.assertEqual(result["counts"]["attempted"], 6)
        self.assertEqual(result["counts"]["evaluated"], 5)
        self.assertEqual(result["counts"]["joint"]["success"], 2)
        self.assertEqual(result["counts"]["fit"]["targets"]["n"], 15)
        self.assertEqual(result["counts"]["transfer"]["protected"]["n"], 25)
        g = result["policies"]["guarded"]
        self.assertEqual((g["n"], g["attempted"], g["evaluated"]), (4, 3, 2))
        self.assertEqual([g[p]["success"] for p in ("fit", "transfer", "joint")], [1, 2, 1])
        self.assertEqual(g["joint"]["harm_screen"], dict(n=2, true_positive=0, true_negative=0,
                                                         false_alarm=1, false_safe=1))
        self.assertEqual(g["joint"]["protected_screen"]["false_alarm"], 0)
        self.assertEqual(g["fit"]["protected"]["losses"], 1)
        self.assertEqual(g["fit"]["targets"]["retained"], 1)
        self.assertEqual(g["fit"]["targets"]["wrong_to_wrong"], 1)
        self.assertEqual(g["fit"]["targets"]["winner_changes"], 5)
        self.assertEqual(g["fit"]["targets"]["margin_up"], 4)
        comparison = g["vs_span"]["joint"]
        self.assertEqual(comparison["win_ids"], ["j000"])
        self.assertEqual(comparison["loss_ids"], ["j001"])
        self.assertEqual(comparison["tie_ids"], ["j002", "j003"])
        self.assertEqual(comparison["both_evaluated"]["n"], 2)
        self.assertEqual(comparison["both_evaluated"]["losses"], 0)
        self.assertEqual(result["policies"]["span"]["vs_span"]["joint"]["ties"], 4)
        w = result["rows"][3]["writes"][WRITES.index("guarded")]
        self.assertEqual(w["fit"]["wrong_to_wrong"], ["T3"])
        self.assertEqual(w["fit"]["actual"]["protected_lost"], ["P1"])
        self.assertFalse(w["joint"])
        self.assertTrue(w["forecast_joint"])
        self.assertEqual(result, score(json.loads(json.dumps({"jobs": jobs}, sort_keys=True))))
        json.dumps(result, allow_nan=False)

    def test_preservation_does_not_count_as_new_and_joint_harm_is_a_union(self):
        job = _job(0, "11011111")
        _write(job, "span", fit="11111111", transfer="11111111")
        _write(job, "mean", fit="00111111", transfer="00101111")
        result = score({"jobs": [job]})
        self.assertEqual(result["policies"]["span"]["fit"]["targets"]["gains"], 1)
        self.assertEqual(result["policies"]["span"]["fit"]["success"], 0)
        self.assertEqual(result["policies"]["mean"]["joint"]["harm"], 1)
        self.assertEqual(result["policies"]["mean"]["joint"]["collateral"], 1)
        self.assertEqual(result["policies"]["mean"]["fit"]["targets"]["losses"], 2)
        self.assertEqual(result["rows"][0]["parent"]["fit"]["unblocked_misses"], ["T3"])

    def test_zero_margin_tie_and_unrelated_tied_winners(self):
        job = _job(0)
        entry = _write(job)
        for obs in (job["parent"]["fit"], entry["sides"]["fit"]["actual"]):
            obs["ties"][0], obs["margins"][0] = True, 0.
            obs["ties"][2] = True  # two other tokens tie above the requested one
        result = score({"jobs": [job]})
        group = result["policies"]["guarded"]["fit"]["targets"]
        self.assertEqual((group["ties"], group["tie_disagreements"]), (2, 2))
        self.assertEqual(group["winner_changes"], 2)
        entry["sides"]["fit"]["actual"]["ties"][0] = False
        with self.assertRaises(ValueError):
            score({"jobs": [job]})

    def test_prefix_conflicts_are_fit_only_and_count_even_when_they_block_success(self):
        job = _job(0)
        job["conflicts"] = [["T1", "P1"]]
        entry = _write(job, fit="11001111")
        side = entry["sides"]["fit"]
        side["exposure"][0] += 1e-9
        result = score({"jobs": [job]})
        self.assertEqual(result["policies"]["guarded"]["transfer"]["success"], 1)
        self.assertEqual(result["policies"]["guarded"]["fit"]["success"], 0)
        self.assertEqual(result["rows"][0]["parent"]["fit"]["unblocked_misses"], ["T2", "T3"])
        for key, change in (("forecast", _obs("11011111")), ("changed", [False] * 8),
                            ("exposure", [-1., 0., 0., 1., 0., 0., 0., 0.])):
            bad = deepcopy(job)
            bad["writes"][WRITES.index("guarded")]["sides"]["fit"][key] = change
            with self.assertRaises(ValueError):
                score({"jobs": [bad]})
        job = _job(0, "10011111")
        job["conflicts"] = [["T1", "P1"]]
        entry = _write(job, fit="11111111")
        entry["sides"]["fit"]["actual"]["margins"][0] += 1e-9
        score({"jobs": [job]})
        entry["sides"]["fit"]["forecast"] = _obs("01111111")
        with self.assertRaises(ValueError):
            score({"jobs": [job]})

    def test_same_tied_references_cannot_reverse_priority(self):
        job = _job(0)
        job["conflicts"] = [["T1", "P1"]]
        entry = _write(job, fit="11001111")
        for row in (job["parent"]["fit"], entry["sides"]["fit"]["actual"]):
            for idx in (0, 3):
                row["ties"][idx] = True
                row["margins"][idx] = 0.
        with self.assertRaisesRegex(ValueError, "tie priorities"):
            score({"jobs": [job]})

    def test_full_denominator_includes_every_unused_slot(self):
        jobs = [_job(i) for i in range(12)]
        result = score({"jobs": jobs})
        self.assertEqual(result["counts"]["statuses"]["absent"], 96)
        self.assertEqual(result["counts"]["joint"]["harm_screen"]["n"], 0)
        for item in result["policies"].values():
            self.assertEqual(item["vs_span"]["joint"]["ties"], 12)
            self.assertEqual(item["vs_span"]["joint"]["both_evaluated"]["n"], 0)
        self.assertIsNone(result["rows"][0]["writes"][0]["joint"])
        for invalid in ([], jobs + [_job(12)], jobs[::-1], [_job(0), _job(0)]):
            with self.assertRaises(ValueError):
                score({"jobs": invalid})

    def test_all_target_bit_patterns_with_and_without_collateral(self):
        for before in range(8):
            for after in range(8):
                for collateral in (False, True):
                    job = _job(0, f"{before:03b}11111")
                    mask = f"{after:03b}" + ("11011" if collateral else "11111")
                    _write(job, "span", mask, mask)
                    result = score({"jobs": [job]})["policies"]["span"]
                    new = (after & ~before).bit_count()
                    lost = (before & ~after).bit_count()
                    self.assertEqual(result["joint"]["success"], int(new >= 2 and not lost and not collateral))
                    self.assertEqual(result["joint"]["harm"], int(bool(lost) or collateral))
                    self.assertEqual(result["fit"]["targets"]["gains"], new)
                    self.assertEqual(result["transfer"]["targets"]["losses"], lost)

    def test_malformed_values_and_assignments_fail_closed(self):
        for mutate in (lambda j, w, s: j["writes"].reverse(),
                       lambda j, w, s: j["writes"].pop(),
                       lambda j, w, s: j.update(conflicts=[["T0", "P2"]]),
                       lambda j, w, s: j.update(conflicts=[["T1", "P1"]] * 2),
                       lambda j, w, s: j["parent"].update(fit=_obs("00001111")),
                       lambda j, w, s: w.update(relative=.1000001),
                       lambda j, w, s: w.update(relative=0),
                       lambda j, w, s: w.update(relative=True),
                       lambda j, w, s: w.update(relative=None),
                       lambda j, w, s: w.update(status="absent", relative=None),
                       lambda j, w, s: w.update(status="over_cap", sides={}),
                       lambda j, w, s: w.update(status="over_cap", relative=.2),
                       lambda j, w, s: w.update(sides={}),
                       lambda j, w, s: s["changed"].__setitem__(0, False),
                       lambda j, w, s: s["changed"].__setitem__(4, 0),
                       lambda j, w, s: s["exposure"].__setitem__(0, float("nan")),
                       lambda j, w, s: s["actual"]["hits"].pop(),
                       lambda j, w, s: s["forecast"]["margins"].__setitem__(0, -1.),
                       lambda j, w, s: s["forecast"]["margins"].__setitem__(0, float("inf")),
                       lambda j, w, s: s["actual"]["ties"].__setitem__(0, True)):
            job = _job(0)
            w = _write(job)
            mutate(job, w, w["sides"].get("fit"))
            with self.assertRaises(ValueError):
                score({"jobs": [job]})


if __name__ == "__main__":
    unittest.main()
