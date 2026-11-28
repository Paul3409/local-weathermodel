"""Prototype: quantized little-endian grids, gzip transport, explicit missing values."""
import gzip
import json
import struct
import math

MISSING = 65535

def encode(values, width, height, minimum, step):
    if width <= 0 or height <= 0 or len(values) != width * height:
        raise ValueError("Invalid grid dimensions")
    if not math.isfinite(minimum) or not math.isfinite(step) or step <= 0:
        raise ValueError("Invalid quantization")
    codes = []
    for v in values:
        if v is None or not math.isfinite(v):
            codes.append(MISSING)
            continue
        q = round((v - minimum) / step)
        if not 0 <= q < MISSING:
            raise ValueError("Value outside encoding range")
        codes.append(q)
    header = json.dumps(dict(width=width,height=height,minimum=minimum,step=step,missing=MISSING), separators=(",",":")).encode()
    return gzip.compress(struct.pack("<I",len(header))+header+struct.pack("<"+"H"*len(codes),*codes),mtime=0)

def decode(blob):
    raw = gzip.decompress(blob)
    n, = struct.unpack_from("<I",raw)
    meta = json.loads(raw[4:4+n])
    codes = struct.unpack_from("<"+"H"*(meta["width"]*meta["height"]),raw,4+n)
    return meta,[None if q == MISSING else meta["minimum"]+q*meta["step"] for q in codes]
