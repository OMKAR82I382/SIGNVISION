import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from suggestions import Composer, Suggestions

class TestComposer(unittest.TestCase):
    def test_letters_and_repeat(self):
        c=Composer()
        for ch in 'HELLO': c.gesture(ch)
        self.assertEqual(c.text,'HELLO')
        self.assertEqual(c.commit(),'HELLO')
        self.assertEqual(c.buffer,'')
        self.assertEqual(c.words,['HELLO'])
    def test_suggestions(self):
        c=Composer(); s=Suggestions()
        for ch in 'HEL': c.gesture(ch)
        self.assertIn('HELLO',s.get(c.buffer,c.words))
        c.choose('HELLO')
        self.assertIn('HOW ARE YOU',s.get(c.buffer,c.words))
        c.choose('HOW ARE YOU'); self.assertEqual(c.text,'HELLO HOW ARE YOU')
    def test_clear_and_delete(self):
        c=Composer(); c.gesture('1'); c.gesture('2'); c.backspace()
        self.assertEqual(c.text,'1'); c.gesture('CLEAR'); self.assertEqual(c.text,'')
    def test_full_word(self):
        c=Composer(); self.assertEqual(c.gesture('THANK YOU'),'THANK YOU')
        self.assertEqual(c.text,'THANK YOU')
    def test_unknown_prefix(self):
        self.assertEqual(Suggestions().get('ZZZZ',[]),[])
if __name__=='__main__': unittest.main()
