import unittest
from scripts.iterative_lexicon_search import valid_two_edits


class BoundTests(unittest.TestCase):
    def test_two_different_units(self):
        self.assertTrue(valid_two_edits('Ban,  nha 123','Bàn,  nhà 123'))
        self.assertFalse(valid_two_edits('ban nha xa','bàn nhà xá'))
    def test_protect_numbers_spacing_punctuation(self):
        for text in ['bàn nhà 124','bàn  nhà 123','bàn! nhà 123']:
            self.assertFalse(valid_two_edits('ban nha 123',text))
    def test_no_double_edit_same_unit(self):
        self.assertFalse(valid_two_edits('ban nha','bóng nha'))
        self.assertFalse(valid_two_edits('ban nha','ban nha'))


if __name__=='__main__': unittest.main()
