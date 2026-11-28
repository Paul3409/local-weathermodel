"""Synthetic codec benchmark; not a real DWD map or total site estimate."""
from grid_codec import encode, decode
import math
import unittest
from pathlib import Path

class CodecTest(unittest.TestCase):
    def test_roundtrip(self):
        values = [-30, -0.1, 0, 45, None, float("nan")]
        meta, restored = decode(encode(values,3,2,-40,0.1))
        for a,b in zip(values[:4],restored[:4]):
            self.assertAlmostEqual(a,b)
        self.assertEqual(restored[4:], [None,None])
    def test_overflow(self):
        with self.assertRaises(ValueError):
            encode([100000],1,1,0,0.1)
    def test_dimensions(self):
        with self.assertRaises(ValueError):
            encode([1],2,2,0,1)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CodecTest)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    for w,h in [(450,450),(500,350)]:
        values = [8+12*math.sin(x/70)*math.cos(y/90)+2*math.sin((x+y)/13) for y in range(h) for x in range(w)]
        blob = encode(values,w,h,-40,0.1)
        _, restored = decode(blob)
        assert max(abs(a-b) for a,b in zip(values,restored)) <= 0.050001
        print(f"{w}x{h}: {len(blob):,} bytes; synthetic field only")
        Path(f"prototype-{w}x{h}.grid.gz").write_bytes(blob)
