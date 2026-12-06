# make_fixture.py — quant.gguf and quant.expected for test_decoder.c's dequantisation test:
# for every block type NeuroMZ dequantises, a tensor of 2 x 512 values made of random blocks (their scales set to
# ordinary float16 numbers), and the values the gguf Python package's reference dequantisation gives
# (Q8_K, which the package does not dequantise: d * q by hand). One IQ3_S tensor is there to be refused by name.
# Run once with the gguf package installed:   python make_fixture.py
import numpy as np
import gguf
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

rng = np.random.default_rng(244)
# type: byte offsets of its float16 scales in a block (Q8_K: a float32 at 0)
SCALES = {T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0], T.Q2_K: [80, 82], T.Q3_K: [108],
          T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208], T.Q8_K: [], T.IQ4_NL: [0], T.IQ4_XS: [0], T.IQ3_S: [0]}
w = gguf.GGUFWriter("quant.gguf", "test")
expected = []
for t, offs in SCALES.items():
    elems, nb = gguf.GGML_QUANT_SIZES[t]
    n_blocks = 2 * 512 // elems
    raw = rng.integers(0, 256, size=(n_blocks, nb), dtype=np.uint8)
    for o in offs:
        raw[:, o:o + 2] = np.frombuffer(rng.uniform(0.001, 0.05, n_blocks).astype(np.float16).tobytes(), np.uint8).reshape(-1, 2)
    if t == T.Q8_K:
        raw[:, 0:4] = np.frombuffer(rng.uniform(0.001, 0.05, n_blocks).astype(np.float32).tobytes(), np.uint8).reshape(-1, 4)
        d = raw[:, 0:4].copy().view(np.float32).reshape(-1, 1)
        vals = (d * raw[:, 4:260].copy().view(np.int8).astype(np.float32)).reshape(-1)
    else:
        vals = dequantize(raw.reshape(-1), t).reshape(-1).astype(np.float32)
    w.add_tensor(t.name, raw.reshape(2, -1), raw_dtype=t)  # 2 rows of 512 values, as bytes
    if t != T.IQ3_S:
        expected.append(vals)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
np.concatenate(expected).astype("<f4").tofile("quant.expected")
