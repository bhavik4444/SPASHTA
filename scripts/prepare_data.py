"""
Download and organise public datasets into the layout train.py expects, with
OFFICIAL, DISJOINT train/val/test splits:

    <out>/clean/{train,val,test}/   speech     LibriSpeech
    <out>/noise/{train,val,test}/   impulsive  FSD50K: gunshots, explosions, booms,
                                               fireworks, thunder
    <out>/bg/{train,val,test}/      stationary FSD50K: wind, rain, engines, trucks,
                                               road vehicles, aircraft
    <out>/rir/{train,val,test}/     reverb     OpenSLR 28: simulated RIRs for
                                               training, REAL measured RIRs for
                                               val/test

Why these, and what they are not
--------------------------------
* LibriSpeech (OpenSLR 12, CC BY 4.0): read audiobook speech, 16 kHz.
  train-clean-100, dev-clean and test-clean have disjoint speakers, so test
  numbers measure unseen voices. It is read speech recorded on consumer
  microphones, not radio-headset speech under stress; expect a domain gap.
* FSD50K (Zenodo 4060432, CC-BY dataset licence; clip licences vary between
  CC0 / CC-BY / CC-BY-NC, see the dataset's metadata): human-verified
  Freesound clips. The dev "train"/"val" and the eval split are disjoint
  clips and uploaders were kept apart by the dataset authors. Clips whose
  labels include any human voice or music are dropped, because a "noise"
  file containing speech teaches the model to delete speech. Gunshot clips
  here are mostly civilian/recorded-for-sound-design firearms and
  fireworks, NOT calibrated battlefield recordings.
* OpenSLR 28 RIRS_NOISES (Apache 2.0): simulated room impulse responses
  for training; real measured RIRs (RWCP, REVERB challenge, AIR) held out
  for val/test so reverb robustness is measured on real rooms.
* Your own recordings: --include_sample_data copies <repo>/sample_data into
  the TRAIN split only (they are 5 speech clips and 6 noise clips; too few to
  test on).

Requires internet (on Kaggle: Settings -> Internet on). Disk: about 12-16 GB
peak with the defaults; downloads are deleted after extraction.

    python scripts/prepare_data.py --out /tmp/spashta_data
    python scripts/prepare_data.py --out data --max_train_hours 20 --skip_rir
"""
import argparse
import csv
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

OPENSLR_MIRRORS = ["https://www.openslr.org/resources", "https://us.openslr.org/resources",
                   "https://openslr.elda.org/resources", "https://openslr.magicdatatech.com/resources"]
HF_FSD_REPO = "Fhrozen/FSD50k"
ZENODO_FSD = "https://zenodo.org/records/4060432/files"

# FSD50K label -> (SPASHTA folder, category name used in file names/reports)
FSD_CLASSES = {
    "Gunshot_and_gunfire": ("noise", "gunshot"),
    "Explosion": ("noise", "explosion"),
    "Boom": ("noise", "boom"),
    "Fireworks": ("noise", "fireworks"),
    "Thunder": ("noise", "thunder"),
    "Wind": ("bg", "wind"),
    "Rain": ("bg", "rain"),
    "Engine": ("bg", "engine"),
    "Truck": ("bg", "truck"),
    "Motor_vehicle_(road)": ("bg", "road_vehicle"),
    "Aircraft": ("bg", "aircraft"),
}
# a clip carrying any of these labels is dropped (labels are smeared up the
# ontology, so Human_voice / Music catch every speech / music sub-class)
EXCLUDE_LABELS = {"Human_voice", "Speech", "Music", "Singing", "Musical_instrument",
                  "Human_group_actions", "Crowd", "Chatter", "Laughter", "Shout",
                  "Yell", "Screaming", "Whispering", "Conversation"}


# ===========================================================================
# Download helpers
# ===========================================================================
def download(urls, dst, desc=""):
    """Try each URL in turn; stream to dst with a coarse progress print."""
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  have {dst.name}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in ([urls] if isinstance(urls, str) else urls):
        try:
            print(f"  downloading {desc or dst.name} from {url}")
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, step = 0, 0
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and done * 10 // total > step:
                        step = done * 10 // total
                        print(f"    {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
            tmp.replace(dst)
            return dst
        except Exception as exc:                                  # noqa: BLE001
            last = exc
            print(f"    failed: {exc}")
    raise RuntimeError(f"could not download {dst.name}: {last}")


def openslr(resource, name):
    return [f"{m}/{resource}/{name}" for m in OPENSLR_MIRRORS]


# ===========================================================================
# Speech: LibriSpeech
# ===========================================================================
def prepare_librispeech(out, tmp, subsets, max_train_hours, seed):
    split_of = {"train-clean-100": "train", "train-clean-360": "train",
                "dev-clean": "val", "test-clean": "test"}
    for sub in subsets:
        split = split_of[sub]
        dst = out / "clean" / split
        marker = dst / f".done_{sub}"
        if marker.exists():
            print(f"LibriSpeech {sub}: already prepared")
            continue
        tar = download(openslr(12, f"{sub}.tar.gz"), tmp / f"{sub}.tar.gz")
        print(f"  extracting {sub} -> {dst}")
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "r|gz") as tf:          # one streaming pass
            for m in tf:
                if m.isfile() and m.name.endswith(".flac"):
                    tf.extract(m, dst)
        tar.unlink()
        if split == "train" and max_train_hours > 0:
            cap_hours(dst / "LibriSpeech" / sub, max_train_hours, seed)
        marker.touch()


def cap_hours(root, hours, seed):
    """Keep at most `hours` of audio, spread evenly over ALL speakers (more
    speakers beats more minutes per speaker for generalisation)."""
    by_spk = defaultdict(list)
    for f in sorted(root.rglob("*.flac")):
        by_spk[f.relative_to(root).parts[0]].append(f)
    rng = random.Random(seed)
    for v in by_spk.values():
        rng.shuffle(v)
    budget = hours * 3600.0
    keep, used, i = set(), 0.0, 0
    while used < budget:
        progressed = False
        for spk in sorted(by_spk):
            if i < len(by_spk[spk]) and used < budget:
                f = by_spk[spk][i]
                used += sf.info(str(f)).duration
                keep.add(f)
                progressed = True
        if not progressed:
            break
        i += 1
    removed = 0
    for files in by_spk.values():
        for f in files:
            if f not in keep:
                f.unlink()
                removed += 1
    print(f"  kept {used / 3600:.1f} h from {len(by_spk)} speakers "
          f"({len(keep)} files, removed {removed})")


# ===========================================================================
# Noise: FSD50K (per-clip download from the Hugging Face mirror, or Zenodo)
# ===========================================================================
def read_fsd_labels(tmp, source):
    """Returns [(fname, labels:set, split)] with split in train/val/test."""
    rows = []
    for name in ("dev.csv", "eval.csv"):
        path = tmp / "fsd_labels" / name
        if not path.exists():
            if source == "hf":
                from huggingface_hub import hf_hub_download
                got = hf_hub_download(HF_FSD_REPO, f"labels/{name}", repo_type="dataset",
                                      local_dir=tmp / "fsd_hf")
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(got, path)
            else:
                z = download(f"{ZENODO_FSD}/FSD50K.ground_truth.zip?download=1",
                             tmp / "FSD50K.ground_truth.zip")
                with zipfile.ZipFile(z) as zf:
                    for n in zf.namelist():
                        if n.endswith(("dev.csv", "eval.csv")):
                            path.parent.mkdir(parents=True, exist_ok=True)
                            (tmp / "fsd_labels" / Path(n).name).write_bytes(zf.read(n))
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                split = "test" if name == "eval.csv" else ("val" if r.get("split") == "val"
                                                           else "train")
                rows.append((r["fname"], set(r["labels"].split(",")), split))
    return rows


def select_fsd(rows, caps, seed):
    """Pick clips per (class, split), skipping voice/music, at most `caps`."""
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    taken = set()
    chosen = []                                  # (fname, split, folder, category)
    count = defaultdict(int)
    for label, (folder, cat) in FSD_CLASSES.items():
        for fname, labels, split in rows:
            if label not in labels or labels & EXCLUDE_LABELS or fname in taken:
                continue
            if count[(cat, split)] >= caps[split]:
                continue
            chosen.append((fname, split, folder, cat))
            taken.add(fname)
            count[(cat, split)] += 1
    print("  FSD50K selection (category: train/val/test):")
    for cat in sorted({c for _, (_, c) in FSD_CLASSES.items()}):
        print(f"    {cat:13s} {count[(cat, 'train')]:4d} / {count[(cat, 'val')]:4d} / "
              f"{count[(cat, 'test')]:4d}")
    return chosen


def fetch_fsd_hf(chosen, out, tmp, workers=16):
    from huggingface_hub import hf_hub_download

    def one(item):
        fname, split, folder, cat = item
        dst = out / folder / split / f"{cat}__{fname}.wav"
        if dst.exists():
            return True
        sub = "eval" if split == "test" else "dev"
        got = None
        for attempt in range(4):                 # anonymous HF access can 429
            try:
                got = hf_hub_download(HF_FSD_REPO, f"clips/{sub}/{fname}.wav",
                                      repo_type="dataset", local_dir=tmp / "fsd_hf")
                break
            except Exception as exc:                               # noqa: BLE001
                if "404" in str(exc) or "EntryNotFound" in type(exc).__name__:
                    return False
                time.sleep(2 ** attempt * 3)
        if got is None:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(got, dst)
        return True

    # fail fast if the mirror layout is not what we expect
    probe = [one(c) for c in chosen[:3]]
    if not any(probe):
        raise RuntimeError("Hugging Face FSD50K mirror did not return clips")
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(one, chosen[3:]))
    n_ok = sum(probe) + sum(ok)
    print(f"  downloaded {n_ok}/{len(chosen)} clips from the Hugging Face mirror")


def fetch_fsd_zenodo(chosen, out, tmp):
    """Fallback: download the official multi-part zips (dev 25 GB, eval 6 GB),
    extract only the chosen clips, delete the zips. Slow but authoritative."""
    need = defaultdict(list)
    for fname, split, folder, cat in chosen:
        need["eval" if split == "test" else "dev"].append((fname, split, folder, cat))
    parts = {"dev": ["z01", "z02", "z03", "z04", "z05", "zip"], "eval": ["z01", "zip"]}
    for sub, items in need.items():
        base = f"FSD50K.{sub}_audio"
        files = [download(f"{ZENODO_FSD}/{base}.{p}?download=1", tmp / f"{base}.{p}")
                 for p in parts[sub]]
        merged = tmp / f"{base}_merged.zip"
        if shutil.which("zip") is None:
            raise RuntimeError("the Zenodo fallback needs the `zip` tool to join the "
                               "multi-part archive (apt-get install zip)")
        subprocess.run(["zip", "-s", "0", str(tmp / f"{base}.zip"), "--out", str(merged)],
                       check=True)
        for f in files:
            f.unlink()
        want = {f"{base}/{fname}.wav": (split, folder, cat, fname)
                for fname, split, folder, cat in items}
        with zipfile.ZipFile(merged) as zf:
            for n in zf.namelist():
                if n in want:
                    split, folder, cat, fname = want[n]
                    dst = out / folder / split / f"{cat}__{fname}.wav"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(zf.read(n))
        merged.unlink()


def prepare_fsd(out, tmp, caps, seed, source):
    marker = out / ".done_fsd50k"
    if marker.exists():
        print("FSD50K: already prepared")
        return
    print("FSD50K: selecting defence-relevant clips")
    if source == "hf":
        try:
            rows = read_fsd_labels(tmp, "hf")
            chosen = select_fsd(rows, caps, seed)
            fetch_fsd_hf(chosen, out, tmp)
            marker.touch()
            return
        except Exception as exc:                                    # noqa: BLE001
            print(f"  Hugging Face mirror failed ({exc}); falling back to Zenodo")
    rows = read_fsd_labels(tmp, "zenodo")
    chosen = select_fsd(rows, caps, seed)
    fetch_fsd_zenodo(chosen, out, tmp)
    marker.touch()


# ===========================================================================
# RIRs: OpenSLR 28
# ===========================================================================
def prepare_rir(out, tmp, max_sim, seed):
    marker = out / ".done_rir"
    if marker.exists():
        print("RIRs: already prepared")
        return
    z = download(openslr(28, "rirs_noises.zip"), tmp / "rirs_noises.zip")
    rng = random.Random(seed)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        sim = [n for n in names if n.startswith("RIRS_NOISES/simulated_rirs/")
               and n.endswith(".wav")]
        real = [n for n in names if n.startswith("RIRS_NOISES/real_rirs_isotropic_noises/")
                and n.endswith(".wav") and "noise" not in Path(n).name.lower()]
        rng.shuffle(sim)
        sim = sim[:max_sim]
        for n in sim:
            dst = out / "rir" / "train" / ("sim__" + n.split("simulated_rirs/")[1]
                                           .replace("/", "_"))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))
        for n in real:
            name = Path(n).name
            h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 2
            split = "val" if h == 0 else "test"
            dst = out / "rir" / split / f"real__{name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))
    z.unlink()
    print(f"  RIRs: {len(sim)} simulated (train), {len(real)} real (split val/test)")
    marker.touch()


# ===========================================================================
def copy_sample_data(repo, out):
    src = Path(repo) / "sample_data"
    n = 0
    for kind in ("clean", "noise", "bg"):
        for f in sorted((src / kind).glob("*.wav")):
            stem = f.stem.replace(" ", "_").lower()
            prefix = {"clean": "spashta", "noise": "military", "bg": "spashta"}[kind]
            cat = stem if kind != "clean" else "sample"
            dst = out / kind / "train" / f"{prefix}_{cat}__{stem}.wav"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
            n += 1
    print(f"copied {n} sample_data file(s) into the train split")


def summarise(out):
    print("\nPrepared data:")
    for kind in ("clean", "noise", "bg", "rir"):
        parts = []
        for split in ("train", "val", "test"):
            d = out / kind / split
            files = [p for p in d.rglob("*") if p.suffix.lower() in (".wav", ".flac")] \
                if d.exists() else []
            parts.append(f"{split} {len(files)}")
        print(f"  {kind:5s}: " + ", ".join(parts))


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--tmp", default=None, help="download scratch (default <out>/_downloads)")
    p.add_argument("--speech_subsets", nargs="+",
                   default=["train-clean-100", "dev-clean", "test-clean"])
    p.add_argument("--max_train_hours", type=float, default=40.0,
                   help="cap training speech (0 = keep all of train-clean-100, ~100 h)")
    p.add_argument("--fsd_source", choices=["hf", "zenodo"], default="hf")
    p.add_argument("--cap_train", type=int, default=400, help="max FSD clips per class, train")
    p.add_argument("--cap_val", type=int, default=60)
    p.add_argument("--cap_test", type=int, default=120)
    p.add_argument("--max_sim_rirs", type=int, default=4000)
    p.add_argument("--skip_speech", action="store_true")
    p.add_argument("--skip_fsd", action="store_true")
    p.add_argument("--skip_rir", action="store_true")
    p.add_argument("--include_sample_data", action="store_true", default=True)
    p.add_argument("--no_sample_data", dest="include_sample_data", action="store_false")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    tmp = Path(args.tmp) if args.tmp else out / "_downloads"
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    if not args.skip_speech:
        prepare_librispeech(out, tmp, args.speech_subsets, args.max_train_hours, args.seed)
    if not args.skip_fsd:
        prepare_fsd(out, tmp, {"train": args.cap_train, "val": args.cap_val,
                               "test": args.cap_test}, args.seed, args.fsd_source)
    if not args.skip_rir:
        prepare_rir(out, tmp, args.max_sim_rirs, args.seed)
    if args.include_sample_data:
        copy_sample_data(args.repo, out)
    shutil.rmtree(tmp, ignore_errors=True)
    # dataset.prepare_pools uses the official splits only when a kind has all
    # three split folders, so make sure none is missing even if it is empty
    for kind in ("clean", "noise", "bg", "rir"):
        if (out / kind).is_dir():
            for split in ("train", "val", "test"):
                (out / kind / split).mkdir(parents=True, exist_ok=True)
    summarise(out)


if __name__ == "__main__":
    sys.exit(main())
