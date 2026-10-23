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
GROUP_ORDER = ('GMST KYWD LCRT AACT TXST GLOB CLAS FACT HDPT HAIR EYES RACE SOUN ASPC MGEF SCPT LTEX ENCH SPEL SCRL ACTI TACT ARMO BOOK CONT DOOR INGR LIGH MISC APPA STAT SCOL MSTT PWAT '
               'GRAS TREE CLDC FLOR FURN WEAP AMMO NPC_ LVLN KEYM ALCH IDLM COBJ PROJ HAZD SLGM LVLI WTHR CLMT SPGD RFCT REGN NAVI CELL WRLD DIAL QUST IDLE PACK CSTY LSCR LVSP ANIO '
               'WATR EFSH EXPL DEBR IMGS IMAD FLST PERK BPTD ADDN AVIF CAMS CPTH VTYP MATT IPCT IPDS ARMA ECZN LCTN MESG RGDL DOBJ LGTM MUSC FSTP FSTS SMBN SMQN SMEN DLBR MUST DLVW '
               'WOOP SHOU EQUP RELA SCEN ASTP OTFT ARTO MATO MOVT SNDR DUAL SNCT SOPM COLL CLFM REVB').split()
def sort_groups(items):
    """top-level groups in Skyrim's standard order (in place); True if anything moved. The game resolves some references while loading a record (a spell's
    magic effects): a group appended after the records that use it left them empty (2026-10-22: an MGEF group after SPEL = abilities without effects)"""
    rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    head = [it for it in items if it[0] != 'G']; groups = [it for it in items if it[0] == 'G']
    srt = sorted(groups, key=lambda it: rank.get(bytes(it[1][8:12]).decode('latin1'), len(rank)))
    if srt == groups: return False
    items[:] = head + srt; return True
AUTHOR = 'Weak1ings'
def set_author(path, name=AUTHOR):
    """the plugin's author (TES4 CNAM) = name, in place; True if it changed. Every shipped plugin carries the mod author's name (user, 2026-10-22: 'Weak1ings';
    the Creation Kit writes the CK user name, the generators used to write other names)"""
    b = open(path, 'rb').read(); items = parse(b, 0, len(b)); t = items[0]
    if bytes(t[1][:4]) != b'TES4': raise ValueError('not a plugin: ' + path)
    s = subs(t[2]); want = name.encode('latin1') + b'\0'
    cur = next((x for st, x in s if st == b'CNAM'), None)
    if cur == want: return False
    if cur is None: s.insert(1, [b'CNAM', want])
    else: s = [[st, want if st == b'CNAM' else x] for st, x in s]
    t[2] = unsubs(s); open(path, 'wb').write(ser(items)); return True
