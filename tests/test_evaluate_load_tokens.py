import importlib
import sys
import types
import unittest
from unittest import mock


class FakeIds:
    """Minimal stand-in for a (1, n) token tensor."""

    def __init__(self, n, start=0):
        self.shape = (1, n)
        self.start = start

    def __getitem__(self, key):
        rows, cols = key
        assert rows == slice(None)
        return FakeIds(cols.stop - cols.start, start=cols.start)


def _stub_modules():
    torch = types.ModuleType("torch")
    torch.Tensor = FakeIds
    torch.no_grad = lambda: (lambda fn: fn)
    torch.hstack = lambda chunks: list(chunks)
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = mock.Mock()
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = lambda it, *a, **k: it
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = mock.Mock()
    transformers.AutoTokenizer = mock.Mock()
    quantizer = types.ModuleType("paroquant.inference.backends.transformers.quantizer")
    return {
        "torch": torch,
        "datasets": datasets,
        "tqdm": tqdm,
        "transformers": transformers,
        "paroquant.inference.backends.transformers.quantizer": quantizer,
    }


class LoadTokensTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, _stub_modules())
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("paroquant.cli.evaluate", None)
        self.addCleanup(sys.modules.pop, "paroquant.cli.evaluate", None)
        self.evaluate = importlib.import_module("paroquant.cli.evaluate")

    def _run(self, lengths, seq_len):
        data = [{"text": str(n)} for n in lengths]
        self.evaluate.load_dataset = lambda *a, **k: data
        tokenizer = lambda text, return_tensors=None: types.SimpleNamespace(input_ids=FakeIds(int(text)))
        return self.evaluate._load_tokens("c4", seq_len, tokenizer, seed=0)

    def test_exact_seq_len_document_does_not_crash(self):
        chunks = self._run([8, 20], seq_len=8)
        self.assertEqual(len(chunks), 256)
        self.assertTrue(all(c.shape == (1, 8) for c in chunks))

    def test_seq_len_plus_one_document_uses_offset_zero(self):
        chunks = self._run([9], seq_len=8)
        self.assertEqual(len(chunks), 256)
        self.assertTrue(all(c.shape == (1, 8) and c.start == 0 for c in chunks))


if __name__ == "__main__":
    unittest.main()
