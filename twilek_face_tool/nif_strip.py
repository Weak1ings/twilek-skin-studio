"""
nif_strip - make named shapes of a Skyrim SE NIF truly invisible by clearing their shader + alpha references (like KS Hairdos' VirtualHead / VirtualGround collision shapes, which have no shader block at all).
pyNifly always creates a default shader for a new shape, which the game then draws; the references are patched in the saved file instead (the orphaned shader blocks stay in the file and are ignored).
"""
import struct


def strip_shaders(path, name_prefix="Virtual", names=None):
    """names: exactly these shapes (otherwise every shape whose name contains name_prefix)"""
    d = bytearray(open(path, "rb").read()); p = d.index(b"\n") + 1
    ver, = struct.unpack_from("<I", d, p); p += 4; p += 1                                  # version, endian
    uver, nblocks, uver2 = struct.unpack_from("<III", d, p); p += 12
    for _ in range(3): n = d[p]; p += 1 + n                                                # author / process script / export script (short strings)
    ntypes, = struct.unpack_from("<H", d, p); p += 2; types = []
    for _ in range(ntypes): n, = struct.unpack_from("<I", d, p); p += 4; types.append(bytes(d[p:p + n]).decode()); p += n
    tidx = struct.unpack_from("<%dH" % nblocks, d, p); p += 2 * nblocks
    sizes = struct.unpack_from("<%dI" % nblocks, d, p); p += 4 * nblocks
    nstr, maxlen = struct.unpack_from("<II", d, p); p += 8; strings = []
    for _ in range(nstr): n, = struct.unpack_from("<I", d, p); p += 4; strings.append(bytes(d[p:p + n]).decode("latin1")); p += n
    ngroups, = struct.unpack_from("<I", d, p); p += 4 + 4 * ngroups
    off = p; patched = []
    for i in range(nblocks):
        t = types[tidx[i]]
        if t in ("BSTriShape", "BSDynamicTriShape", "BSSubIndexTriShape"):
            q = off; ni, = struct.unpack_from("<i", d, q); name = strings[ni] if 0 <= ni < len(strings) else ""; q += 4
            nex, = struct.unpack_from("<I", d, q); q += 4 + 4 * nex; q += 4                 # extra data refs, controller
            q += 4 + 12 + 36 + 4 + 4                                                       # flags, translation, rotation, scale, collision ref
            q += 16                                                                         # bounding sphere
            if (name in names) if names is not None else (name_prefix in name):
                skin, shader, alpha = struct.unpack_from("<iii", d, q); struct.pack_into("<ii", d, q + 4, -1, -1); patched.append((name, shader, alpha))
        off += sizes[i]
    open(path, "wb").write(bytes(d)); return patched
