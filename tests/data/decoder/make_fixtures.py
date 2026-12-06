# make_fixtures.py — the weights files of test_decoder.c's tiny decoder in the formats Python writes:
# tiny.bin (torch.save), tiny.onnx (initializers only), tiny-folded.onnx (the
# Linear weights as transposed MatMul constants named onnx::MatMul_N, as torch.onnx's constant folding
# writes them, used by nodes named after their modules), evil.bin (a pickle that names os.system, which
# the reader must refuse). Run once with torch and onnx installed:
#     python make_fixtures.py
# The values follow the C test's formula, so every format must give the same net.
import io, pickle, zipfile
import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper

V, D, H, K, HD, F = 270, 8, 2, 1, 4, 12
SHAPES = [("model.embed_tokens.weight", (V, D)), ("model.layers.0.input_layernorm.weight", (D,)),
          ("model.layers.0.self_attn.q_proj.weight", (H * HD, D)), ("model.layers.0.self_attn.k_proj.weight", (K * HD, D)),
          ("model.layers.0.self_attn.v_proj.weight", (K * HD, D)), ("model.layers.0.self_attn.o_proj.weight", (D, H * HD)),
          ("model.layers.0.post_attention_layernorm.weight", (D,)), ("model.layers.0.mlp.gate_proj.weight", (F, D)),
          ("model.layers.0.mlp.up_proj.weight", (F, D)), ("model.layers.0.mlp.down_proj.weight", (D, F)),
          ("model.norm.weight", (D,))]

def values(ti, shape):
    n = int(np.prod(shape))
    v = np.array([((i * 7 + ti * 13) % 17 - 8) / 64.0 for i in range(n)], dtype=np.float32)
    if len(shape) == 1: v += 1.0  # a norm's gain
    return v.reshape(shape)

sd = {name: torch.from_numpy(values(ti, shape)) for ti, (name, shape) in enumerate(SHAPES)}
sd["model.layers.0.mlp.up_proj.weight"] = sd["model.layers.0.mlp.up_proj.weight"].half()  # a half tensor too
torch.save(sd, "tiny.bin")

inits = [numpy_helper.from_array(values(ti, shape).astype(np.float16) if "gate" in name else values(ti, shape), name)
         for ti, (name, shape) in enumerate(SHAPES)]
onnx.save_model(helper.make_model(helper.make_graph([], "weights", [], [], initializer=inits)), "tiny.onnx")

folded, nodes = [], []
for ti, (name, shape) in enumerate(SHAPES):
    v = values(ti, shape)
    if len(shape) == 2 and "embed" not in name:
        const = "onnx::MatMul_%d" % (100 + ti)
        folded.append(numpy_helper.from_array(np.ascontiguousarray(v.T), const))
        mod = "/" + name[: -len(".weight")].replace(".", "/").replace("/layers/", "/layers.")
        nodes.append(helper.make_node("MatMul", ["x%d" % ti, const], ["y%d" % ti], name=mod + "/MatMul"))
    else:
        folded.append(numpy_helper.from_array(v, name))
onnx.save_model(helper.make_model(helper.make_graph(nodes, "folded", [], [], initializer=folded)), "tiny-folded.onnx")

class Evil:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
    z.writestr("evil/data.pkl", pickle.dumps({"x": Evil()}, protocol=2))
open("evil.bin", "wb").write(buf.getvalue())
