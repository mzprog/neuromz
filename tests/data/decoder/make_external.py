# make_external.py — tiny-external.onnx: tiny.onnx with every initializer's values moved to a separate file,
# tiny-external.onnx.data, as onnx.save_model(..., save_as_external_data=True) writes a model of 2 GB or more
# (each TensorProto: data_location EXTERNAL, external_data location/offset/length; offsets aligned to 64).
# Python's standard library only (the protocol buffers by hand), so it runs anywhere:
#     python make_external.py
import struct

def varint(b, i):
    v = s = 0
    while True:
        c = b[i]; i += 1
        v |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return v, i

def enc_varint(v):
    out = bytearray()
    while True:
        c = v & 0x7F; v >>= 7
        if v:
            out.append(c | 0x80)
        else:
            out.append(c)
            return bytes(out)

def fields(b):
    """(field, wire type, raw bytes of the whole field, payload) of a message"""
    i = 0
    while i < len(b):
        start = i
        key, i = varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(b, i); payload = v
        elif wt == 1:
            payload = b[i:i + 8]; i += 8
        elif wt == 2:
            n, i = varint(b, i); payload = b[i:i + n]; i += n
        elif wt == 5:
            payload = b[i:i + 4]; i += 4
        else:
            raise ValueError("wire type %d" % wt)
        yield f, wt, b[start:i], payload

def ld(f, payload):  # a length-delimited field
    return enc_varint(f << 3 | 2) + enc_varint(len(payload)) + payload

def entry(key, value):  # StringStringEntryProto: 1 key, 2 value
    return ld(1, key.encode()) + ld(2, value.encode())

LOC = "tiny-external.onnx.data"
data = bytearray()

def tensor(b):
    out, raw = bytearray(), None
    for f, wt, whole, payload in fields(b):
        if f == 9 and wt == 2:
            raw = payload
        else:
            out += whole
    if raw is None:
        return bytes(out)
    while len(data) % 64:
        data.append(0)
    off = len(data)
    data.extend(raw)
    for k, v in (("location", LOC), ("offset", str(off)), ("length", str(len(raw)))):
        out += ld(13, entry(k, v))
    out += enc_varint(14 << 3 | 0) + enc_varint(1)  # data_location: EXTERNAL
    return bytes(out)

def graph(b):
    out = bytearray()
    for f, wt, whole, payload in fields(b):
        out += ld(5, tensor(payload)) if f == 5 and wt == 2 else whole
    return bytes(out)

src = open("tiny.onnx", "rb").read()
model = bytearray()
for f, wt, whole, payload in fields(src):
    model += ld(7, graph(payload)) if f == 7 and wt == 2 else whole
open("tiny-external.onnx", "wb").write(model)
open(LOC, "wb").write(data)
print("tiny-external.onnx: %d bytes; %s: %d bytes" % (len(model), LOC, len(data)))
