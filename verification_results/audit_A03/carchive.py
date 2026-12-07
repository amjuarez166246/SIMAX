import struct, zlib, sys, os
MAGIC = b'MEI\014\013\012\013\016'
def extract(path, outdir):
    data = open(path, 'rb').read()
    pos = data.rfind(MAGIC)
    cookie = data[pos:pos+88]
    magic, pkglen, tocoff, toclen, pyver = struct.unpack('!8sIIII', cookie[:24])
    start = pos + 88 - pkglen if len(data) - pos >= 88 else None
    # overlay start: pkg ends at end of cookie
    pkg_end = pos + 88
    pkg_start = pkg_end - pkglen
    toc = data[pkg_start+tocoff: pkg_start+tocoff+toclen]
    entries = []; i = 0
    while i < len(toc):
        esize, epos, csize, usize, flag, typ = struct.unpack('!IIIIBc', toc[i:i+18])
        name = toc[i+18:i+esize].rstrip(b'\0').decode('utf8', 'replace')
        entries.append((name, epos, csize, usize, flag, typ)); i += esize
    os.makedirs(outdir, exist_ok=True)
    for name, epos, csize, usize, flag, typ in entries:
        blob = data[pkg_start+epos: pkg_start+epos+csize]
        if flag == 1: blob = zlib.decompress(blob)
        if typ in (b'x', b'b', b'd', b'z', b'Z') or not name.endswith('.pyc'):
            fn = os.path.join(outdir, name.replace('/', os.sep))
            os.makedirs(os.path.dirname(fn) or outdir, exist_ok=True)
            if name and not name.endswith('/'):
                open(fn, 'wb').write(blob)
    return entries, pyver
if __name__ == '__main__':
    e, v = extract(sys.argv[1], sys.argv[2])
    print('python', v, 'entries', len(e))
    for x in e:
        if not x[0].startswith(('lib', 'tcl', 'tk', 'base_library', 'python3', 'PyInstaller')) and 'pyi' not in x[0]:
            print(x[0], x[5], x[3])
