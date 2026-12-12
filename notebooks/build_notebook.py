"""Builds notebooks/spashta_kaggle_train.ipynb. Edit the cells here, then run
`python notebooks/build_notebook.py` so the .ipynb never drifts from source."""
import argparse
from pathlib import Path

import nbformat as nbf

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="write the notebook with QUICK = True")
ap.add_argument("--model", choices=["high", "lite"], default="high", help="architecture preset to train")
ap.add_argument("--resume", action="store_true",
                help='RESUME_FROM = "auto": continue from a previous run attached as input')
ap.add_argument("--out", default=None, help="output path (default: next to this script)")
cli = ap.parse_args()

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# SPASHTA — train and evaluate on public data (Kaggle)

End-to-end run on a Kaggle GPU notebook:

1. get the code (an attached `spashta_code` dataset if present, otherwise clone the repo branch), install the few missing packages
2. download **LibriSpeech** (speech), **FSD50K** gunshot/explosion/vehicle/wind clips (noise) and **OpenSLR-28** room impulse responses, with official disjoint train/val/test splits
3. build a fixed **test set** from test-split files only (unseen speakers, unseen noise clips, real measured rooms)
4. score the **existing** checkpoints on it (their first truly held-out numbers)
5. train a new model with a time budget and automatic resume
6. score old vs new vs a classical Wiener filter, by SNR and noise type
7. export the INT8 blob for the ESP32-S3 and verify it
8. zip everything into `/kaggle/working/spashta_outputs.zip`

**Before you run:** Settings → Accelerator **GPU T4 x2** or **P100**, Settings → **Internet on** (needs a phone-verified Kaggle account). Then *Run all*. A full run is ~11 h, inside Kaggle's 12 h limit; `QUICK = True` runs the whole pipeline in ~50 min with tiny settings to check it works first.

If the session dies, re-run: data preparation skips finished steps, and training resumes from `train_state.pt` if you attach the previous run's output as an input dataset (see the config cell)."""))

cells.append(code("""import os, time
SESSION_START = time.time()
# ---------------- configuration ----------------
QUICK = __QUICK__             # True: smoke test of the whole pipeline (~50 min)
REPO_URL = "https://github.com/bhavik4444/SPASHTA.git"
BRANCH = "ml-training-refresh"

MODEL = "__MODEL__"                # "high" (~125k trainable params) or "lite" (~24k, what the ESP32 firmware runs)
TRAIN_HOURS_BUDGET = 9.0      # upper limit for train.py; the train cell lowers it to what is left
SESSION_HOURS = 11.6          # Kaggle stops GPU sessions at 12 h
POST_TRAIN_HOURS = 1.1        # final evaluation, DNSMOS, INT8 verify and zip (~45 min measured)
MAX_TRAIN_SPEECH_HOURS = 40   # subset of LibriSpeech train-clean-100, spread over all 251 speakers
P_REVERB = 0.3                # fraction of training speech convolved with a simulated room

# Resume: attach a previous run's output (Add Input -> your notebook output) and
# point this at its train_state.pt, or "auto" to find a train_state.pt under
# /kaggle/input (notebooks/kaggle_push.py --resume_dir uploads one as a dataset).
# The previous baseline scores are reused too.
RESUME_FROM = __RESUME__

WORK = "/kaggle/working"
DATA = "/tmp/spashta_data"          # large, not saved with the notebook output
CACHE = "/tmp/spashta_cache"
RUN = f"{WORK}/new_model"
TEST_SET = f"{WORK}/test_set"
RESULTS = f"{WORK}/results"

if QUICK:
    TRAIN_HOURS_BUDGET, MAX_TRAIN_SPEECH_HOURS = 0.15, 2
PREV_RUN = None
if RESUME_FROM == "auto":
    import glob
    found = sorted(glob.glob("/kaggle/input/**/train_state.pt", recursive=True))
    assert found, "RESUME_FROM='auto' but no train_state.pt under /kaggle/input"
    RESUME_FROM = found[0]
if RESUME_FROM:
    PREV_RUN = os.path.dirname(RESUME_FROM)
    print("resuming from", RESUME_FROM)"""))

cells.append(code("""import os, subprocess, sys, json, shutil, time, glob
import glob, tarfile
os.chdir(WORK)
if not os.path.isdir("SPASHTA"):
    # Code from an attached dataset (notebooks/kaggle_push.py uploads the
    # current commit as one), so unpushed work can be run; else clone GitHub.
    trees = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/CODE_VERSION", recursive=True)]
    tars = glob.glob("/kaggle/input/**/spashta_code.tar*", recursive=True)
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall("SPASHTA")
    elif trees:   # Kaggle may unpack the archive on upload
        shutil.copytree(sorted(trees, key=len)[0], "SPASHTA")
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, "SPASHTA"], check=True)
os.chdir(f"{WORK}/SPASHTA")
print("code version:", open("CODE_VERSION").read().strip() if os.path.exists("CODE_VERSION") else
      subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)

# Kaggle images already ship torch, torchaudio, soundfile, scipy, matplotlib
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # per-clip bars made a 7,800-line log
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pesq", "pystoi",
                "onnxruntime", "einops", "huggingface_hub"], check=True)
# optional: a Hugging Face token (Add-ons -> Secrets, name HF_TOKEN) avoids
# anonymous rate limits when fetching ~4-6k FSD50K clips
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("using HF_TOKEN from Kaggle secrets")
except Exception:
    pass
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /tmp /kaggle/working | tail -2
!nproc"""))

cells.append(md("""## 1. Data

LibriSpeech `train-clean-100` / `dev-clean` / `test-clean` have **disjoint speakers**. FSD50K `dev-train` / `dev-val` / `eval` are **disjoint clips**; clips tagged with any voice or music are dropped so the model is never taught that speech is noise. Simulated RIRs train, real measured RIRs (RWCP, REVERB, AIR) are held out. Your `sample_data` recordings go into **train only**.

Takes ~30–45 min the first time (most of it is the 6 GB LibriSpeech download and decoding)."""))

cells.append(code("""t0 = time.time()
args = ["--out", DATA, "--max_train_hours", str(MAX_TRAIN_SPEECH_HOURS)]
if QUICK:
    args += ["--cap_train", "40", "--cap_val", "8", "--cap_test", "12", "--max_sim_rirs", "200"]
arg_str = " ".join(args)
!python scripts/prepare_data.py {arg_str}
print(f"data ready in {(time.time() - t0) / 60:.1f} min")
!du -sh {DATA}"""))

cells.append(md("""## 2. Fixed test set

Mixed only from **test-split** files, every item contains interference, 4 SNR phases (easy +8..+20 dB, moderate 0..+8, hard −8..0, extreme −20..−8), 25% reverberant speech with **real** room responses. The CSV logs the exact recipe of every file (SNR, noise files, burst count, peak-to-speech ratio, reverb)."""))

cells.append(code("""n_per_phase = 25 if QUICK else 150
!python sound_mixer.py --data_root {DATA} --cache_dir {CACHE} --out_root {TEST_SET} \\
    --split test --n_per_phase {n_per_phase} --p_reverb 0.25 --seed 2026
!head -5 {TEST_SET}/csvs/mix_log.csv"""))

cells.append(md("""## 3. Baseline: the existing checkpoints on unseen data

`model_high` and `model_lite` in the repo were trained on 5 speech clips and 6 noise clips, and their published numbers were measured on mixtures of those same clips. This is the first measurement on speakers and noise they have never heard. `noisy` is the untouched input; `wiener` is a classical DSP filter (no training)."""))

cells.append(code("""limit = "--limit 60" if QUICK else ""
# same seed and data -> same test set, so a resumed run reuses the baseline
# scores (uploaded as before__<file>) instead of spending ~20 min on them
prev_before = sorted(glob.glob(f"{PREV_RUN}/before__*")) if PREV_RUN else []
if prev_before:
    os.makedirs(f"{RESULTS}/before", exist_ok=True)
    for f in prev_before:
        shutil.copy(f, f"{RESULTS}/before/" + os.path.basename(f)[len("before__"):])
    print("reused baseline scores from", PREV_RUN)
else:
    !python evaluate.py --eval_root {TEST_SET} --out {RESULTS}/before {limit} \\
        --checkpoints trained_models/model_high/best_model.pt trained_models/model_lite/best_model.pt
from IPython.display import Markdown, display
display(Markdown(open(f"{RESULTS}/before/summary.md").read()))"""))

cells.append(md("""## 4. Train

Presets match the two shipped architectures, so a new `lite` checkpoint drops straight into the existing ESP32 firmware after INT8 export. Selection uses a fixed-weight validation loss on the **val** split (dev-clean speakers, FSD dev-val clips, real RIRs); the **test** split is never touched during training. `--time_budget_hours` makes the run stop cleanly and save `train_state.pt` before the session limit, and `--fit_epochs_to_budget` measures the first epoch and shrinks the schedule so the learning-rate decay actually finishes inside the budget."""))

cells.append(code("""presets = {
    "high": "--base_channels 32 --n_dpgrnn 3 --dilations 1 2 4 8 16 --df_order 5 --df_bins 64",
    "lite": "--base_channels 16 --n_dpgrnn 2 --dilations 1 2 5 --df_order 3 --df_bins 48",
}
epochs, steps, val_items = (3, 50, 64) if QUICK else (200, 1000, 1024)
# Data prep and the baseline evaluation take a variable 1-2 h (downloads), so
# give training whatever is left of the session after reserving the tail.
left = SESSION_HOURS - POST_TRAIN_HOURS - (time.time() - SESSION_START) / 3600
budget = round(min(TRAIN_HOURS_BUDGET, left), 2)
print(f"session elapsed {(time.time() - SESSION_START) / 3600:.2f} h -> training budget {budget} h")
assert budget > 0.1, "no time left to train in this session"
cmd = (f"python train.py --data_root {DATA} --cache_dir {CACHE} --out_dir {RUN} "
       f"{presets[MODEL]} --epochs {epochs} --steps_per_epoch {steps} --val_items {val_items} "
       f"--batch_size 16 --num_workers {os.cpu_count()} --p_reverb {P_REVERB} "
       f"--snr_min -15 --snr_max 20 --curriculum_epochs 15 --supp_ramp_epochs 50 "
       f"--time_budget_hours {budget} --fit_epochs_to_budget --patience 40")
if RESUME_FROM:
    # A resume restores architecture, mixing, loss and the (budget-fitted)
    # schedule from train_state.pt; only machine/session settings are passed.
    os.makedirs(RUN, exist_ok=True)
    for f in ("best_model.pt", "last_model.pt", "history.csv"):   # keep the best so far
        src = os.path.join(os.path.dirname(RESUME_FROM), f)
        if os.path.exists(src) and not os.path.exists(f"{RUN}/{f}"):
            shutil.copy(src, RUN)
    cmd = (f"python train.py --resume {RESUME_FROM} --data_root {DATA} --cache_dir {CACHE} "
           f"--out_dir {RUN} --num_workers {os.cpu_count()} "
           f"--time_budget_hours {budget}")
print(cmd)
!{cmd} 2>&1 | grep -v "^    step"
!tail -3 {RUN}/history.csv | cut -c1-120"""))

cells.append(code("""import pandas as pd, matplotlib.pyplot as plt
h = pd.read_csv(f"{RUN}/history.csv")
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(h.epoch, h.train, label="train"); ax[0].plot(h.epoch, h.val, label="val (fixed weights)")
ax[0].set_title("loss"); ax[0].legend()
ax[1].plot(h.epoch, h.val_sisdr_imp); ax[1].set_title("val SI-SDR improvement (dB)")
for c in [c for c in h.columns if c.startswith("imp_")]:
    ax[2].plot(h.epoch, h[c], label=c[4:])
ax[2].set_title("val SI-SDR improvement by input SNR"); ax[2].legend(fontsize=8)
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{RUN}/training_curves.png", dpi=120); plt.show()"""))

cells.append(md("""## 5. Old vs new on the same unseen test set"""))

cells.append(code("""!python evaluate.py --eval_root {TEST_SET} --out {RESULTS}/after {limit} --save_audio \\
    --checkpoints {RUN}/best_model.pt trained_models/model_high/best_model.pt trained_models/model_lite/best_model.pt
display(Markdown(open(f"{RESULTS}/after/summary.md").read()))"""))

cells.append(md("""## 6. Real recordings (no clean reference)

There is no clean speech for a real field recording, so PESQ/STOI are impossible; DNSMOS P.835 (a neural predictor of listening-test scores) is the available objective proxy. It was trained on office/home noise, so treat it as a rough signal and **listen** to the files in `results/real/enhanced/`. Put your own recordings in a Kaggle dataset and add its path to `real_dirs`."""))

cells.append(code("""real_in = f"{WORK}/real_in"
os.makedirs(real_in, exist_ok=True)
shutil.copy("examples/normal/noisy.wav", f"{real_in}/demo_normal.wav")
shutil.copy("examples/extreme/noisy.wav", f"{real_in}/demo_extreme.wav")
real_dirs = [real_in]          # e.g. + ["/kaggle/input/my-field-recordings"]
for d in real_dirs[1:]:
    for f in os.listdir(d):
        if f.lower().endswith((".wav", ".flac")):
            shutil.copy(os.path.join(d, f), real_in)
!python evaluate.py --real_dir {real_in} --out {RESULTS}/real \\
    --checkpoints {RUN}/best_model.pt trained_models/model_high/best_model.pt
display(Markdown(open(f"{RESULTS}/real/dnsmos.md").read()))"""))

cells.append(md("""## 7. INT8 export for the ESP32-S3

Same exporter and verifier the firmware already uses. `verify_export.py` compares float vs int8 SI-SDR on test files; only flash a blob whose verdict is OK. The firmware currently runs the **lite** architecture."""))

cells.append(code("""!python quantization/export_int8.py --checkpoint {RUN}/best_model.pt --repo . --out {RUN}/gtcrn_int8.bin
!python quantization/verify_export.py --checkpoint {RUN}/best_model.pt --blob {RUN}/gtcrn_int8.bin \\
    --repo . --eval_root {TEST_SET} --limit 48 | tail -4"""))

cells.append(code("""# package everything worth keeping (checkpoints, curves, tables, a few audio examples)
out = f"{WORK}/spashta_outputs"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(RUN, f"{out}/new_model", ignore=shutil.ignore_patterns("*.tmp"))
shutil.copytree(RESULTS, f"{out}/results", ignore=shutil.ignore_patterns("enhanced"))
for name in sorted(os.listdir(f"{RESULTS}/after/enhanced"))[:3]:
    src = f"{RESULTS}/after/enhanced/{name}"
    files = sorted(os.listdir(src))[::max(1, len(os.listdir(src)) // 8)][:8]
    os.makedirs(f"{out}/audio_examples/{name}", exist_ok=True)
    for f in files:
        shutil.copy(f"{src}/{f}", f"{out}/audio_examples/{name}/{f}")
        shutil.copy(f"{TEST_SET}/mixed/{f}", f"{out}/audio_examples/{name}/noisy_{f}")
shutil.copytree(f"{RESULTS}/real/enhanced", f"{out}/real_enhanced")
shutil.copy(f"{TEST_SET}/csvs/mix_log.csv", f"{out}/test_set_mix_log.csv")
shutil.make_archive(out, "zip", out)
print("download:", out + ".zip")
!du -sh {out}.zip"""))

cells[1]["source"] = cells[1]["source"].replace("__QUICK__", "True" if cli.quick else "False") \
    .replace("__MODEL__", cli.model) \
    .replace("__RESUME__", '"auto"' if cli.resume else "None")
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"     # stable ids, so rebuilding gives a clean diff
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
})
out = Path(cli.out) if cli.out else Path(__file__).with_name("spashta_kaggle_train.ipynb")
nbf.write(nb, out)
print("wrote", out)
