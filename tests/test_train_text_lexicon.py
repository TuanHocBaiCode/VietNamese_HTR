import unittest
from scripts.train_text_lexicon import TrainTextLexicon, edits_one


class LexiconTests(unittest.TestCase):
    def test_edit_distance_bound(self):
        self.assertTrue(edits_one('ban','bàn')); self.assertTrue(edits_one('ba','ban'))
        self.assertFalse(edits_one('ban','ban')); self.assertFalse(edits_one('ban','bóng'))

    def test_protected_symbols_and_spacing(self):
        lm=TrainTextLexicon(['bàn nhà 123']*3)
        texts=lm.propose('Ban,  123 ABC1.')
        self.assertIn('Bàn,  123 ABC1.',texts)
        self.assertTrue(all(s.endswith('  123 ABC1.') for s in texts))
        self.assertEqual(lm.propose('123 ABC1.'),[])

    def test_model_only_uses_supplied_text(self):
        lm=TrainTextLexicon(['bàn nhà']*2)
        self.assertEqual(lm.alternatives('ban'),['bàn'])
        self.assertEqual(lm.propose('ban',budget=0),[])
        self.assertEqual(lm.propose('bAn'),[])
        self.assertGreater(lm.score('bàn nhà'),lm.score('xa lạ'))


if __name__ == '__main__': unittest.main()
