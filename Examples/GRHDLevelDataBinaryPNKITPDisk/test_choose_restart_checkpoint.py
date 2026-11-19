import struct
import tempfile
import unittest
from pathlib import Path

from choose_restart_checkpoint import choose, read_candidate


def checkpoint(path, time, signature=b"test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"KITPCHK1" + struct.pack("<Iiiiiii", 1, 36, 1, 1, 0, 1, 1)
    data += struct.pack("<ddd", time, time + 1, time + 1)
    data += struct.pack("<QQQQ", 0, 0, 0, 0)
    data += struct.pack("<dddddddQQQ", *([0.0]*7 + [0]*3))
    data += struct.pack("<Q", len(signature)) + signature + struct.pack("<Q", 36)
    path.write_bytes(data + struct.pack("<36d", *([0.0]*36)))


class RestartSelectionTests(unittest.TestCase):
    def test_seed_then_newest_complete_compatible_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / "seed.bin"
            checkpoint(seed, 5.5)
            self.assertEqual(choose(seed, root), seed)
            latest = root / "attempt_0/checkpoints/new.bin"
            checkpoint(latest, 6.0)
            checkpoint(root / "attempt_1/checkpoints/older.bin", 5.75)
            checkpoint(root / "attempt_2/checkpoints/wrong.bin", 8.0, b"different")
            truncated = root / "attempt_3/checkpoints/truncated.bin"
            checkpoint(truncated, 9.0)
            truncated.write_bytes(truncated.read_bytes()[:-8])
            checkpoint(root / "attempt_4/checkpoints/new.bin.tmp", 10.0)
            checkpoint(root / "attempt_5/checkpoints/nan.bin", float("nan"))
            self.assertEqual(choose(seed, root), latest)

    def test_invalid_seed_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            seed = Path(directory) / "bad.bin"
            seed.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                read_candidate(seed)


if __name__ == "__main__":
    unittest.main()
