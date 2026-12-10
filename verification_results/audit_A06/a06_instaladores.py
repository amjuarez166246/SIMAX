"""Auditoría A06 — inspección de los instaladores v1.5.2 (H6).

Extrae el CArchive de PyInstaller con verification_results/audit_A03/carchive.py, abre el payload ZIP,
lee installer_variant.json e installer_build_meta.json y compara cada archivo del payload con
`git archive v1.5.2-a05`. Variables: SIMAV_ROOT (clon git con etiquetas), EXE_DIR, A06_OUT.
"""
import hashlib, io, json, os, subprocess, sys, tarfile, tempfile, zipfile
ROOT = os.environ["SIMAV_ROOT"]; EXE_DIR = os.environ["EXE_DIR"]; OUT = os.environ["A06_OUT"]
sys.path.insert(0, os.path.join(ROOT, "verification_results", "audit_A03"))
import carchive

def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()

tag = "v1.5.2-a05"
commit = git("rev-parse", f"{tag}^{{commit}}"); tagobj = git("rev-parse", tag)
arch = {}
with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(["git", "archive", "--format=tar", tag], cwd=ROOT))) as tf:
    for m in tf.getmembers():
        if m.isfile():
            arch[m.name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
lines = [f"Auditoría A06 — instaladores v1.5.2. Etiqueta {tag}: objeto {tagobj}, commit {commit}", ""]
ok_all = True
for var in ("CPU", "GPU"):
    exe = os.path.join(EXE_DIR, f"SIMAV_AXISIMETRICO_{var}_Installer_v1.5.2.exe")
    raw = open(exe, "rb").read()
    lines.append(f"== {var}: {os.path.basename(exe)}  {len(raw)} bytes  SHA-256 {hashlib.sha256(raw).hexdigest()}")
    with tempfile.TemporaryDirectory() as td:
        entries, pyver = carchive.extract(exe, td)
        zips = [os.path.join(dp, f) for dp, _, fs in os.walk(td) for f in fs if f.endswith("_payload.zip")]
        assert zips, "sin payload zip"
        z = zipfile.ZipFile(zips[0])
        names = z.namelist()
        def find(n):
            c = [x for x in names if x.endswith(n)]
            return json.loads(z.read(c[0])) if c else None
        vf = [os.path.join(dp, f) for dp, _, fs in os.walk(td) for f in fs if f == "installer_variant.json"]
        variant = json.load(open(vf[0], encoding="utf-8")) if vf else find("installer_variant.json")
        meta = find("installer_build_meta.json")
        lines.append(f"payload: {os.path.basename(zips[0])} ({len(names)} entradas)")
        lines.append("installer_variant.json: " + json.dumps(variant, sort_keys=True))
        mk = {k: meta.get(k) for k in ("version", "git_hash", "git_describe", "git_dirty") if k in meta}
        lines.append("installer_build_meta.json: " + json.dumps(mk, sort_keys=True))
        fs = meta.get("file_sha256", {})
        bad_sha = []; diff_git = []
        prefix = os.path.commonprefix([n for n in names if not n.endswith("/")]) if False else ""
        for rel, h in fs.items():
            cand = [x for x in names if x.endswith("/" + rel) or x == rel]
            if not cand: bad_sha.append(rel + " (no está en el zip)"); continue
            if hashlib.sha256(z.read(cand[0])).hexdigest() != h: bad_sha.append(rel)
            if arch.get(rel) != h: diff_git.append(rel)
        lines.append(f"archivos en file_sha256: {len(fs)}; SHA-256 incorrectos: {len(bad_sha)}; distintos de git archive {tag}: {len(diff_git)}")
        if diff_git: lines.append("  distintos: " + ", ".join(diff_git[:20]))
        lines.append(f"simav_fit/: {sum(1 for k in fs if k.startswith('simav_fit/'))}  shared/lxcat_readers/: {sum(1 for k in fs if k.startswith('shared/lxcat_readers/'))}  tests/: {sum(1 for k in fs if k.startswith('tests/'))}")
        checks = {
            "version == 1.5.2": variant.get("version") == "1.5.2" and meta.get("version") == "1.5.2",
            "git_dirty == False": variant.get("git_dirty") is False and meta.get("git_dirty") is False,
            "git_describe == v1.5.2-a05": variant.get("git_describe") == tag and meta.get("git_describe") == tag,
            "git_hash == commit (no objeto de etiqueta)": variant.get("git_hash") == commit and meta.get("git_hash") == commit,
            "payload == git archive": not bad_sha and not diff_git and len(fs) > 0,
        }
        for k, v in checks.items():
            lines.append(f"  [{'PASS' if v else 'FAIL'}] {k}"); ok_all &= v
    lines.append("")
lines.append(f"Archivos regulares en git archive {tag}: {len(arch)}")
ARCH = os.environ.get("ARCHIVE_SHA_FILE")
if ARCH and os.path.exists(ARCH):
    lines.append("")
    lines.append("dist/archive/v1.5.1/ (SHA-256 medidos en la carpeta del usuario; referencia: instaladores_v1.5.1.txt de A05):")
    lines.extend(l.rstrip() for l in open(ARCH, encoding="utf-8") if l.strip())
lines.append("VEREDICTO H6 instaladores: " + ("PASS" if ok_all else "FAIL"))
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "instaladores_v1.5.2.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
