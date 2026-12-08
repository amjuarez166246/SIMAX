"""Auditoría A05 — reglas transversales: versión única, tablas integradas bit a bit (M9),
pruebas eliminadas o debilitadas, carpeta electrodeless y archivos borrados.
Variables: SIMAV_ROOT (clon git con etiquetas), A05_OUT."""
import ast, csv, json, os, re, subprocess, sys, tempfile
ROOT = os.environ["SIMAV_ROOT"]; OUT = os.environ["A05_OUT"]; os.makedirs(OUT, exist_ok=True)
OLD, NEW = "v1.5.0-simav-fit", "v1.5.1-a04"
def git(*a): return subprocess.check_output(["git", *a], cwd=ROOT, text=True)
rows = []
def rec(item, value, verdict): rows.append({"item": item, "valor": value, "veredicto": verdict}); print(item, "|", value, "|", verdict, flush=True)

# 1. Versión única
wt_new = tempfile.mkdtemp(); wt_old = tempfile.mkdtemp()
subprocess.check_call(["git", "worktree", "add", "-f", "--detach", wt_new, NEW], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.check_call(["git", "worktree", "add", "-f", "--detach", wt_old, OLD], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
env = dict(os.environ, PYTHONPATH=wt_new)
cli = subprocess.run([sys.executable, "simav_axisimetrico.py", "--version"], cwd=wt_new, capture_output=True, text=True, env=env).stdout.strip()
code = ("import json,shared;from shared.config import SimulationConfig;from shared.manifest import build_run_manifest;"
        "m=build_run_manifest(SimulationConfig(),'numba_cpu');"
        "print(json.dumps({'init':shared.__version__,'manifest':m.get('simav_version') or m.get('version') or m.get('code_version')}))")
r = subprocess.run([sys.executable, "-c", code], cwd=wt_new, capture_output=True, text=True, env=env)
try:
    vv = json.loads(r.stdout.strip().splitlines()[-1])
except Exception:
    vv = {"error": (r.stderr or r.stdout)[-400:]}
pyproj = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(wt_new, "pyproject.toml"), encoding="utf-8").read(), re.M).group(1)
ok = pyproj == "1.5.1" and vv.get("init") == "1.5.1" and vv.get("manifest") == "1.5.1" and cli.endswith("1.5.1")
rec("versión: pyproject / shared.__init__ / CLI --version / build_run_manifest", f"{pyproj} / {vv.get('init')} / {cli} / {vv.get('manifest', vv)}", "PASS" if ok else "FAIL")

# 2. Tablas integradas bit a bit
dump = ("import json,hashlib,numpy as np;from shared.swarm_presets import GAS_SWARM_TABLES as G;out={}\n"
        "for g in ('SF6','N2','CO2','Ar'):\n t=G[g];d={}\n for k,v in vars(t).items():\n  if isinstance(v,np.ndarray): d[k]=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()+':'+str(v.dtype)+str(v.shape)\n  elif isinstance(v,(int,float)) and not isinstance(v,bool): d[k]=repr(v)\n out[g]=d\nprint(json.dumps(out))")
tabs = {}
for tag, wt in ((OLD, wt_old), (NEW, wt_new)):
    rr = subprocess.run([sys.executable, "-c", dump], cwd=wt, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=wt))
    tabs[tag] = json.loads(rr.stdout.strip().splitlines()[-1])
for g in ("SF6", "N2", "CO2", "Ar"):
    a, b = tabs[OLD][g], tabs[NEW][g]
    common = sorted(set(a) & set(b))
    changed = [k for k in common if a[k] != b[k]]
    added = sorted(set(b) - set(a)); removed = sorted(set(a) - set(b))
    rec(f"M9 tabla {g}: campos numéricos comparados", f"{len(common)} iguales salvo {changed}; nuevos {added}; quitados {removed}",
        "PASS" if not changed and not removed else "FAIL")

# 3. Pruebas: ninguna eliminada; listado de funciones renombradas
def test_funcs(tag):
    names = {}
    for f in git("ls-tree", "-r", "--name-only", tag, "tests/").split():
        if f.endswith(".py"):
            src = git("show", f"{tag}:{f}")
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
                    names[n.name] = f
    return names
to, tn = test_funcs(OLD), test_funcs(NEW)
gone = sorted(set(to) - set(tn)); new = sorted(set(tn) - set(to))
rec("pruebas: funciones test_ en v1.5.0 / v1.5.1", f"{len(to)} / {len(tn)}", "—")
rec("pruebas de v1.5.0 que ya no existen con el mismo nombre", ", ".join(gone) or "ninguna", "REVISAR" if gone else "PASS")
rec("pruebas nuevas en v1.5.1", ", ".join(new), "—")

# 4. electrodeless y archivos borrados
st = git("diff", "--stat", OLD, NEW, "--", "electrodeless explanation").strip()
rec("electrodeless explanation/ sin cambios", st or "sin diferencias", "PASS" if not st else "FAIL")
dels = git("diff", "--diff-filter=D", "--name-only", OLD, NEW).strip()
ren = git("diff", "-M", "--diff-filter=R", "--name-status", OLD, NEW).strip()
rec("archivos borrados entre etiquetas", dels or "ninguno", "PASS" if not dels else "REVISAR")
rec("archivos renombrados entre etiquetas", ren.replace("\t", " ") or "ninguno", "—")
for wt in (wt_new, wt_old):
    subprocess.call(["git", "worktree", "remove", "--force", wt], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with open(os.path.join(OUT, "reglas_transversales.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["item", "valor", "veredicto"]); w.writeheader(); w.writerows(rows)
