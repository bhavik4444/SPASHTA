"""Run the Kaggle notebook on the current code without pushing to GitHub.

1. Packs the working tree's tracked files (committed + uncommitted edits) into
   a private Kaggle dataset `<user>/spashta-code`.
2. Builds the notebook (QUICK or full) and pushes it as a private GPU +
   internet kernel with that dataset attached. Kaggle runs it in the
   background ("Save & Run All"); nothing has to stay open here.

Needs the Kaggle CLI (`pip install kaggle`) and an API token from
kaggle.com -> Settings -> API, saved as ~/.kaggle/kaggle.json (chmod 600) or
~/.kaggle/access_token.

    python notebooks/kaggle_push.py --quick     # ~50 min pipeline check
    python notebooks/kaggle_push.py --model lite # full run (~11 h)
    kaggle kernels status <user>/spashta-train-high
    kaggle kernels output <user>/spashta-train-high -p results/kaggle_run1
"""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KAGGLE = str(Path(sys.executable).with_name("kaggle"))


def sh(*cmd, check=True):
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def username(given):
    if given:
        return given
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    if not user:
        sys.exit("could not read the Kaggle username from the token; pass --user")
    return user


def upload_dataset(folder: Path, ds_id: str, message: str):
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": ds_id.split("/")[1], "id": ds_id, "licenses": [{"name": "other"}]}, indent=1))
    exists = subprocess.run([KAGGLE, "datasets", "status", ds_id], capture_output=True, text=True).returncode == 0
    if exists:
        sh(KAGGLE, "datasets", "version", "-p", str(folder), "-m", message)
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(folder))   # private by default
    status = ""
    for _ in range(60):   # the kernel must see the new version, not the old one
        status = subprocess.run([KAGGLE, "datasets", "status", ds_id], capture_output=True, text=True).stdout
        if "ready" in status.lower():
            break
        time.sleep(10)
    print(f"dataset {ds_id}: {status.strip()}")


def pack_code(dst: Path) -> str:
    # `git stash create` snapshots tracked edits without touching the tree;
    # it prints nothing when the tree is clean.
    ref = sh("git", "stash", "create") or "HEAD"
    head = sh("git", "rev-parse", "--short", "HEAD")
    dirty = ref != "HEAD"
    snap = f"+uncommitted@{sh('git', 'rev-parse', '--short', ref)}" if dirty else ""
    version = f"{head}{snap} ({sh('git', 'branch', '--show-current')})"
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "code.tar"
        sh("git", "archive", "--format=tar", "-o", str(raw), ref)
        (Path(tmp) / "CODE_VERSION").write_text(version + "\n")
        with tarfile.open(dst, "w:gz") as out, tarfile.open(raw) as src:
            for m in src.getmembers():
                out.addfile(m, src.extractfile(m) if m.isfile() else None)
            out.add(Path(tmp) / "CODE_VERSION", arcname="CODE_VERSION")
    return version


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="QUICK = True: tiny settings, ~50 min")
    ap.add_argument("--model", choices=["high", "lite"], default="high",
                    help="lite = the architecture the ESP32 firmware runs")
    ap.add_argument("--resume_dir", default=None, metavar="DIR",
                    help="a downloaded run output (new_model/, results/before/) to continue; "
                         "uploaded as the private dataset <user>/spashta-resume")
    ap.add_argument("--user", default=None, help="Kaggle username (default: read from the token)")
    ap.add_argument("--dataset", default="spashta-code")
    ap.add_argument("--kernel", default=None, help="default: spashta-train or spashta-train-quick")
    ap.add_argument("--stage", default=None, help="staging folder (default: a temp dir)")
    args = ap.parse_args()

    user = username(args.user)
    kernel = args.kernel or (f"spashta-train-{args.model}" + ("-quick" if args.quick else "")
                             + ("-resume" if args.resume_dir else ""))
    stage = Path(args.stage or tempfile.mkdtemp(prefix="spashta_kaggle_"))
    ds_dir, k_dir = stage / "dataset", stage / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=True)
    k_dir.mkdir(parents=True, exist_ok=True)

    # ---- code dataset ----
    version = pack_code(ds_dir / "spashta_code.tar.gz")
    size_mb = (ds_dir / "spashta_code.tar.gz").stat().st_size / 1e6
    print(f"packed {version}: {size_mb:.1f} MB")
    ds_id = f"{user}/{args.dataset}"
    upload_dataset(ds_dir, ds_id, version)

    # ---- previous run to resume (flat files: Kaggle keeps no sub-folders) ----
    resume_id = None
    if args.resume_dir:
        src, rs_dir = Path(args.resume_dir), stage / "resume"
        rs_dir.mkdir(exist_ok=True)
        state = src / "new_model" / "train_state.pt"
        if not state.exists():
            sys.exit(f"{state} not found")
        for f in ("train_state.pt", "best_model.pt", "last_model.pt", "history.csv", "run_args.json"):
            if (src / "new_model" / f).exists():
                shutil.copy(src / "new_model" / f, rs_dir / f)
        for f in (src / "results" / "before").glob("*"):
            if f.is_file():
                shutil.copy(f, rs_dir / f"before__{f.name}")
        resume_id = f"{user}/spashta-resume"
        upload_dataset(rs_dir, resume_id, f"resume {src.name}")

    # ---- notebook ----
    nb = k_dir / "spashta_kaggle_train.ipynb"
    build = [sys.executable, str(REPO / "notebooks" / "build_notebook.py"), "--out", str(nb), "--model", args.model] + (["--resume"] if args.resume_dir else [])
    sh(*(build + (["--quick"] if args.quick else [])))
    (k_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{kernel}",
        "title": kernel,
        "code_file": nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [ds_id] + ([resume_id] if args.resume_dir else []),
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=1))
    out = sh(KAGGLE, "kernels", "push", "-p", str(k_dir))
    print(out)
    if "error" in out.lower() or "not valid" in out.lower():   # the CLI exits 0 on these
        sys.exit(1)
    print(f"\nstatus:  kaggle kernels status {user}/{kernel}")
    print(f"outputs: kaggle kernels output {user}/{kernel} -p results/kaggle_{kernel}")


if __name__ == "__main__":
    main()
