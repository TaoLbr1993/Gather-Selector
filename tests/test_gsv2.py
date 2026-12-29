"""Offline tests, no checkpoints or corpus required."""
from pathlib import Path
import tempfile
import unittest

from gsv2.chem import reaction_key, retain
from gsv2.core import Candidate, METHODS, gather, select
from gsv2.__main__ import read_rows, write_predictions, score
from scripts.prepare_data import read_indexes


class ChemistryTests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(reaction_key("C.[OH2:1]>>CO"), reaction_key("O.C>>OC"))
        for left, other in [("O.O", "O"), ("[13CH4]", "C"), ("[Na+]", "[Na]"),
                            ("F[C@H](Cl)Br", "F[C@@H](Cl)Br")]:
            self.assertNotEqual(reaction_key(left + ">>N"), reaction_key(other + ">>N"))

    def test_invalid_inputs(self):
        for text in ("C>O>CC", "C..O>>CC", ">>C", "C>>*", "CC N>>CC"):
            with self.assertRaises(ValueError):
                reaction_key(text)

    def test_screening(self):
        self.assertEqual(gather("O.C>>CO", "CCO", "C.O")[0].rxn, "O.C>>CCO")
        self.assertEqual(gather("O.C>>CO", "OC", "CO"), [])
        self.assertEqual(gather("C>>CO", "[CH4:1]", "*"), [])
        self.assertEqual(gather("C>>CO", "", ""), [])

    def test_retention_and_order(self):
        self.assertEqual(retain("CCO.O.O", "CCN.O"), "CCN.O.O")
        self.assertIsNone(retain("CCO.O", "CCN.O"))
        self.assertIsNone(retain("C.O", "N"))
        pool = gather("CCO.O.O>>CC", "CO", "O.CCN")
        self.assertEqual([x.source for x in pool], ["forward", "retro", "retain"])
        self.assertEqual(pool[2].rxn, "CCN.O.O>>CC")


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.f = Candidate("C>>CC", "forward", "products", .95, -.2, -2.)
        self.r = Candidate("CCO>>CO", "retro", "reactants", .2, -.1, -.1)
        self.k = Candidate("CCO.O>>CO", "retain", "reactants", .8, -.3, -.3)
        self.pool = [self.f, self.r, self.k]

    def test_side_then_candidate(self):
        self.assertIs(select(self.pool), self.k)
        self.assertIs(select(self.pool, "both_ll"), self.r)
        self.assertIs(select(self.pool, "v1"), self.f)
        self.assertIs(select(self.pool, "retro"), self.r)
        self.assertIsNone(select([self.k], "retro"))
        for method in METHODS:
            self.assertIsNone(select([], method))

    def test_missing_likelihood_and_tie(self):
        self.k.lf = None
        self.assertIs(select(self.pool), self.f)
        self.r.sim = self.f.sim
        self.assertIs(select(self.pool, "v1"), self.f)
        self.r.exact = True
        self.assertIs(select(self.pool, "roundtrip"), self.r)


class ProtocolTests(unittest.TestCase):
    def test_frozen_panels(self):
        panels, _ = read_indexes()
        self.assertEqual([len(x) for x in panels.values()], [249, 1000, 1000])

    def test_id_matching_and_denominator(self):
        answers = {i: {"reference": "C>>CO"} for i in "abc"}
        preds = dict(c={"prediction": "ABSTAIN"}, a={"prediction": "C>>OC"},
                     b={"prediction": "invalid"})
        self.assertEqual(score(answers, preds)["methods"]["prediction"],
                         dict(hits=1, invalid=1, abstentions=1, recovery_pct=33.33))
        del preds["b"]
        with self.assertRaises(ValueError):
            score(answers, preds)

    def test_blind_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "blind.csv"
            for text in ("case_id,input,side\na,C>>O,products\n",
                         "case_id,input\na,C>>O\na,C>>O\n"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_rows(path, blind=True)

    def test_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "output.csv"
            pools = {"a": gather("C>>N", "CO", ""), "b": []}
            write_predictions(path, pools, METHODS)
            result = score({i: {"reference": "C>>CO"} for i in pools}, read_rows(path))
            self.assertEqual(result["methods"]["v2"]["hits"], 1)
            self.assertEqual(result["pool_covered"], 1)
            self.assertEqual(result["methods"]["retro"]["abstentions"], 2)
            with self.assertRaises(FileExistsError):
                write_predictions(path, pools, METHODS)


if __name__ == "__main__":
    unittest.main()
