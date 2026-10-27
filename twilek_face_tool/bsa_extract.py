"""bsa_extract - list / extract files from a Skyrim SE (v105, LZ4 frame) .bsa without any extra package.
   python bsa_extract.py <bsa> [substring] [--out folder]   (lists matches; extracts them when --out is given)"""
import os, struct, sys, mmap

def lz4_block(src, size_hint, out=None):
    """one LZ4 block; `out` is the output so far: frames with LINKED blocks (block independence flag clear, e.g. the AE Skyrim - Meshes*.bsa) let a block copy from the blocks before it"""
    out = bytearray() if out is None else out; i = 0; n = len(src)
    while i < n:
        t = src[i]; i += 1; lit = t >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1; lit += b
                if b != 255: break
        out += src[i:i + lit]; i += lit
        if i >= n: break
        off = src[i] | (src[i + 1] << 8); i += 2; ml = t & 15
        if ml == 15:
            while True:
                b = src[i]; i += 1; ml += b
                if b != 255: break
        ml += 4; start = len(out) - off
        for k in range(ml): out.append(out[start + k])
    return bytes(out)

def lz4_frame(src):
    if struct.unpack_from('<I', src, 0)[0] != 0x184D2204: raise ValueError("not an LZ4 frame")
    flg = src[4]; i = 6
    if flg & 0x08: i += 8
    if flg & 0x01: i += 4
    i += 1; out = bytearray(); bchk = bool(flg & 0x10)
    while True:
        bs, = struct.unpack_from('<I', src, i); i += 4
        if bs == 0: break
        raw = bool(bs & 0x80000000); bs &= 0x7fffffff
        if raw: out += src[i:i + bs]
        else: lz4_block(src[i:i + bs], 0, out)
        i += bs
        if bchk: i += 4
    return bytes(out)

class Bsa:
    def __init__(self, path):
        self._f = open(path, 'rb'); self.b = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ); b = self.b   # mapped: only the parts read are loaded (a texture archive is ~660 MB)
        magic, ver, foff, flags, nfold, nfile, tfold, tfile, ftype = struct.unpack_from('<4sIIIIIIIH', b, 0)
        self.ver, self.flags = ver, flags; rec = 24 if ver == 105 else 16; folders = []
        for k in range(nfold):
            o = foff + k * rec
            cnt = struct.unpack_from('<Q I', b, o)[1] if False else struct.unpack_from('<I', b, o + 8)[0]; folders.append(cnt)
        o2 = foff + nfold * rec; blocks = []
        for cnt in folders:
            ln = b[o2]; fname = b[o2 + 1:o2 + ln].decode('latin1'); o2 += 1 + ln; files = []
            for _ in range(cnt):
                h, size, offset = struct.unpack_from('<QII', b, o2); files.append((size, offset)); o2 += 16
            blocks.append((fname, files))
        names = b[o2:o2 + tfile].split(b'\0'); self.entries = []; i = 0
        for fname, files in blocks:
            for size, offset in files:
                self.entries.append((fname + "\\" + names[i].decode('latin1'), size, offset)); i += 1
    def read(self, entry):
        _, size, offset = entry; inv = bool(size & 0x40000000); size &= 0x3fffffff; comp = bool(self.flags & 4) ^ inv
        data = self.b[offset:offset + size]
        if self.flags & 0x100: l = data[0]; data = data[1 + l:]
        if comp: orig, = struct.unpack_from('<I', data, 0); return lz4_frame(data[4:])
        return data

if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]; out = None
    if "--out" in args: k = args.index("--out"); out = args[k + 1]; del args[k:k + 2]
    bsa = Bsa(args[0]); sub = args[1].lower() if len(args) > 1 else ""
    for e in bsa.entries:
        if sub in e[0].lower():
            print(e[0])
            if out:
                p = os.path.join(out, e[0]); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(bsa.read(e))
