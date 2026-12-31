import json
import tempfile
import unittest
from pathlib import Path
from disk_model import check_budget,prepare,GIB

class DiskModelTest(unittest.TestCase):
    def test_headroom(self):
        check_budget(236*GIB,dict(anon=4*GIB,shmem=0))
        with self.assertRaises(RuntimeError):
            check_budget(236*GIB,dict(anon=4*GIB,shmem=106*GIB))

    def test_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"src"
            dst=Path(tmp)/"dst"
            (src/"tokenizer-compat").mkdir(parents=True)
            (src/"tokenizer-compat/tokenizer.json").write_text("{}")
            cfg='{"text_config":{},"vision_config":{}}'
            (src/"config.json").write_text(cfg)
            with self.assertRaises(ValueError):
                prepare(src,dst)
            for i in range(33):
                (src/f"{i}.safetensors").write_bytes(b"fixture")
            prepare(src,dst)
            self.assertEqual((src/"config.json").read_text(),cfg)
            self.assertEqual(json.loads((dst/"config.json").read_text())["model_type"],"qwen4_exp")
            self.assertTrue((dst/"tokenizer-compat/tokenizer.json").samefile(src/"tokenizer-compat/tokenizer.json"))
            with self.assertRaises(FileExistsError):
                prepare(src,dst)

if __name__=="__main__":
    unittest.main()
