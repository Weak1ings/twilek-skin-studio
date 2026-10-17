"""Minimal, size-safe ESP patcher used for the Twi'lek plugin: parses GRUP/record tree, applies edits, re-serialises
with every GRUP/record size recomputed. Records with the compressed flag are copied untouched."""
import struct,sys
def parse(b,o,end):
    items=[]
    while o<end:
        if b[o:o+4]==b'GRUP':
            sz=struct.unpack('<I',b[o+4:o+8])[0]
            items.append(['G',bytearray(b[o:o+24]),parse(b,o+24,o+sz)]); o+=sz
        else:
            sz=struct.unpack('<I',b[o+4:o+8])[0]
            items.append(['R',bytearray(b[o:o+24]),bytes(b[o+24:o+24+sz])]); o+=24+sz
    return items
def ser(items):
    out=bytearray()
    for k,h,c in items:
        if k=='G':
            body=ser(c); h=bytearray(h); struct.pack_into('<I',h,4,24+len(body)); out+=h+body
        else:
            h=bytearray(h); struct.pack_into('<I',h,4,len(c)); out+=h+c
    return bytes(out)
def subs(d):
    q=0;out=[]
    while q<len(d):
        st=bytes(d[q:q+4]); ss=struct.unpack('<H',d[q+4:q+6])[0]; out.append([st,bytes(d[q+6:q+6+ss])]); q+=6+ss
    return out
def unsubs(l): return b''.join(st+struct.pack('<H',len(x))+x for st,x in l)
def walk_records(items):
    for it in items:
        if it[0]=='G': yield from walk_records(it[2])
        else: yield it
def fid(h): return struct.unpack('<I',h[12:16])[0]
def numrecords(items):
    """the TES4 HEDR record count: every record AND every GRUP below the TES4 header (counting only the records is the 'form count error' the Creation Kit complains about)"""
    n = 0
    for it in items:
        if it[0] == 'G': n += 1 + numrecords(it[2])
        elif bytes(it[1][:4]) != b'TES4': n += 1
    return n
def delete_record(items,rtype,formid):
    n=0
    for it in list(items):
        if it[0]=='G': n+=delete_record(it[2],rtype,formid)
        elif bytes(it[1][:4])==rtype and fid(it[1])==formid: items.remove(it); n+=1
    return n
