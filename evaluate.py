"""
Evaluate SPASHTA checkpoints the way a reviewer would: on files the model has
never seen, against a do-nothing baseline AND a classical DSP baseline, broken
down by condition instead of one flattering average.

Two modes.

1) Reference-based (synthetic test set written by sound_mixer.py):

    python evaluate.py --eval_root data_eval/test \
        --checkpoints trained_models/model_high/best_model.pt \
                      trained_models/model_lite/best_model.pt \
        --out results/test

   Scores every file with SI-SDR, PESQ (wide-band), STOI and eSTOI for:
     noisy   the untouched input (the floor any method must beat)
     wiener  a classical decision-directed Wiener filter with a
             minimum-statistics noise tracker (about 40 lines of NumPy, no
             training). If a network cannot clearly beat this, it is not
             earning its parameters.
     <ckpt>  each checkpoint you pass

   Writes per_file.csv, summary.json and summary.md (tables you can paste
   into a README), with mean and 95% confidence interval per group:
   overall, per SNR bucket, per mixer phase, per noise category, and
   impulsive-vs-continuous interference.

   Items with no interference (pure clean speech) are excluded: on those the
   "noisy" SI-SDR is ~150 dB and a single one drags the dataset mean around
   by several dB.

2) No-reference (real recordings, no clean target exists):

    python evaluate.py --real_dir my_field_recordings/ \
        --checkpoints trained_models/model_high/best_model.pt --out results/real

   Runs every checkpoint over the folder, saves the enhanced audio, and
   scores input and outputs with DNSMOS P.835 (SIG / BAK / OVRL).

Also reports model size and real-time factor (processing time / audio time
on this machine's CPU, with --threads threads; < 1.0 means faster than real
time). RTF here is for the offline PyTorch path, not the ESP32 firmware.
"""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from infer import enhance, load_model, read_audio
from train import STFTFrontEnd

SNR_BUCKETS = [(-100, -10, "< -10 dB"), (-10, -5, "-10 to -5 dB"),
               (-5, 0, "-5 to 0 dB"), (0, 5, "0 to 5 dB"),
               (5, 10, "5 to 10 dB"), (10, 100, "> 10 dB")]
METRICS = ("si_sdr", "pesq", "stoi", "estoi")
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")


# ===========================================================================
# Metrics
# ===========================================================================
def si_sdr(est, ref, eps=1e-12):
    ref = ref.astype(np.float64) - ref.mean()
    est = est.astype(np.float64) - est.mean()
    t = (np.dot(est, ref) / (np.dot(ref, ref) + eps)) * ref
    e = est - t
    return float(10 * np.log10((np.dot(t, t) + eps) / (np.dot(e, e) + eps)))


def score(clean, est, sr):
    from pesq import pesq
    from pystoi import stoi
    n = min(len(clean), len(est))
    clean, est = clean[:n], est[:n]
    out = {"si_sdr": si_sdr(est, clean)}
    try:
        out["pesq"] = float(pesq(sr, clean, est, "wb"))
    except Exception:            # PESQ refuses some degenerate inputs
        out["pesq"] = float("nan")
    try:
        out["stoi"] = float(stoi(clean, est, sr, extended=False))
        out["estoi"] = float(stoi(clean, est, sr, extended=True))
    except Exception:
        out["stoi"] = out["estoi"] = float("nan")
    return out


# ===========================================================================
# Classical baseline: decision-directed Wiener + minimum statistics
# ===========================================================================
def wiener_enhance(x, n_fft=512, hop=256, nf_frames=96, smooth_frames=4,
                   nf_bias=1.6, alpha_dd=0.98, gain_floor_db=-20.0):
    """Causal single-channel Wiener filter (Ephraim-Malah decision-directed
    a-priori SNR, Martin-style minimum-statistics noise PSD). Same STFT and the
    same noise-floor tracker settings as the network's feature front-end, so
    the comparison isolates what the learned part adds."""
    from scipy.signal import istft, stft
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    _, _, X = stft(x, nperseg=n_fft, noverlap=n_fft - hop, window=win,
                   boundary="zeros", padded=True)
    P = np.abs(X) ** 2                                         # (F, T)
    Fq, T = P.shape

    # causal moving average then causal running minimum
    k = smooth_frames
    Pp = np.concatenate([np.repeat(P[:, :1], k - 1, axis=1), P], axis=1)
    cs = np.cumsum(Pp, axis=1)
    cs = np.concatenate([np.zeros((Fq, 1)), cs], axis=1)
    Ps = (cs[:, k:] - cs[:, :-k]) / k
    Pm = np.concatenate([np.repeat(Ps[:, :1], nf_frames - 1, axis=1), Ps], axis=1)
    win_view = np.lib.stride_tricks.sliding_window_view(Pm, nf_frames, axis=1)
    noise = win_view.min(axis=-1) * nf_bias + 1e-12            # (F, T)

    gmin = 10 ** (gain_floor_db / 20.0)
    G = np.ones((Fq, T))
    prev = np.zeros(Fq)
    for t in range(T):
        gamma = P[:, t] / noise[:, t]
        xi = alpha_dd * prev + (1 - alpha_dd) * np.maximum(gamma - 1.0, 0.0)
        g = np.maximum(xi / (1.0 + xi), gmin)
        G[:, t] = g
        prev = (g ** 2) * gamma
    _, y = istft(X * G, nperseg=n_fft, noverlap=n_fft - hop, window=win,
                 boundary=True)
    y = y[:len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


# ===========================================================================
# Helpers
# ===========================================================================
def category(name):
    """Prepared data names files '<category>__<id>.wav'; anything else falls
    back to the file stem (e.g. 'gun', 'wind' in sample_data)."""
    stem = Path(name).stem
    return stem.split("__")[0] if "__" in stem else stem


def mean_ci(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    m = float(v.mean())
    ci = float(1.96 * v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan")
    return m, ci, int(v.size)


def method_name(ckpt):
    p = Path(ckpt)
    return p.parent.name if p.stem in ("best_model", "last_model") else p.stem


def run_model(model, stft, cfg, wav, device):
    return enhance(model, stft, wav, device, chunk_sec=30.0, context_sec=3.0,
                   sample_rate=cfg.get("sample_rate", 16000),
                   norm_rms=cfg.get("mix_rms", 0.1))


# ===========================================================================
# Reference-based evaluation
# ===========================================================================
def eval_reference(args, device):
    root = Path(args.eval_root)
    with open(root / "csvs" / "mix_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    keep = []
    for r in rows:
        if r.get("kind", "mixed") != "mixed":
            continue
        if not (r.get("noise_files") or r.get("bg_files")):
            continue
        keep.append(r)
    skipped = len(rows) - len(keep)
    if args.limit:
        keep = keep[:args.limit]
    print(f"{len(keep)} evaluation item(s) ({skipped} without interference skipped)")

    sr = 16000
    methods = {"noisy": None}
    if not args.no_wiener:
        methods["wiener"] = None
    loaded = {}
    for ck in args.checkpoints:
        model, cfg, meta = load_model(ck, device)
        name = method_name(ck)
        loaded[name] = (model, cfg, STFTFrontEnd(cfg.get("n_fft", 512),
                                                 cfg.get("hop_length", 256)).to(device))
        methods[name] = ck
        sr = cfg.get("sample_rate", 16000)

    save_dir = Path(args.out) / "enhanced"
    timing = defaultdict(float)
    audio_sec = 0.0
    per_file = []

    for i, r in enumerate(keep):
        mix = read_audio(root / "mixed" / r["filename"], sr)
        clean = read_audio(root / "target" / r["filename"], sr)
        n = min(len(mix), len(clean))
        mix, clean = mix[:n], clean[:n]
        audio_sec += n / sr

        outs = {"noisy": mix}
        if "wiener" in methods:
            t0 = time.perf_counter()
            outs["wiener"] = wiener_enhance(mix)
            timing["wiener"] += time.perf_counter() - t0
        for name, (model, cfg, stft) in loaded.items():
            t0 = time.perf_counter()
            outs[name] = run_model(model, stft, cfg, mix, device)
            timing[name] += time.perf_counter() - t0
            if args.save_audio:
                (save_dir / name).mkdir(parents=True, exist_ok=True)
                sf.write(save_dir / name / r["filename"], outs[name], sr)

        snr = float(r.get("snr_db") or 0.0)
        cats = sorted({category(x) for x in (r.get("noise_files") or "").split(";") if x})
        bgc = sorted({category(x) for x in (r.get("bg_files") or "").split(";") if x})
        impulsive = int(float(r.get("n_bursts") or 0) > 0)
        for name, y in outs.items():
            s = score(clean, y, sr)
            per_file.append({"file": r["filename"], "method": name, "snr_db": snr,
                             "phase": r.get("phase", ""), "noise_cats": ";".join(cats),
                             "bg_cats": ";".join(bgc), "impulsive": impulsive, **s})
        if (i + 1) % 20 == 0 or i + 1 == len(keep):
            print(f"  {i + 1}/{len(keep)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_file.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_file[0].keys()))
        w.writeheader()
        w.writerows(per_file)

    # ---- grouping ----
    def groups_for(row):
        g = [("overall", "all")]
        for lo, hi, name in SNR_BUCKETS:
            if lo <= row["snr_db"] < hi:
                g.append(("snr", name))
                break
        if row["phase"]:
            g.append(("phase", row["phase"]))
        for c in (row["noise_cats"].split(";") if row["noise_cats"] else []):
            g.append(("noise", c))
        if not row["noise_cats"]:
            g.append(("noise", "(background only)"))
        g.append(("interference", "impulsive bursts" if row["impulsive"]
                  else "continuous only"))
        return g

    agg = defaultdict(lambda: defaultdict(list))   # (kind,group) -> method -> rows
    for row in per_file:
        for key in groups_for(row):
            agg[key][row["method"]].append(row)

    summary = {"n_items": len(keep), "n_skipped_no_interference": skipped,
               "eval_root": str(root), "methods": list(methods), "groups": {}}
    for (kind, group), by_m in agg.items():
        entry = {}
        for m, rs in by_m.items():
            entry[m] = {k: dict(zip(("mean", "ci95", "n"),
                                    mean_ci([x[k] for x in rs]))) for k in METRICS}
        summary["groups"].setdefault(kind, {})[group] = entry

    eff = {}
    for name, (model, cfg, _) in loaded.items():
        eff[name] = {
            "params_total": int(sum(p.numel() for p in model.parameters())),
            "params_trainable": int(sum(p.numel() for p in model.parameters()
                                        if p.requires_grad)),
            "rtf_cpu": timing[name] / max(audio_sec, 1e-9),
        }
    if "wiener" in timing:
        eff["wiener"] = {"params_total": 0, "params_trainable": 0,
                         "rtf_cpu": timing["wiener"] / max(audio_sec, 1e-9)}
    summary["efficiency"] = eff
    summary["threads"] = torch.get_num_threads()
    summary["device"] = str(device)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = render_markdown(summary)
    (out_dir / "summary.md").write_text(md)
    print("\n" + md)


def fmt(e, k, nd):
    m, ci = e[k]["mean"], e[k]["ci95"]
    if not np.isfinite(m):
        return "n/a"
    return f"{m:.{nd}f}" + (f" ± {ci:.{nd}f}" if np.isfinite(ci) else "")


def render_markdown(s):
    methods = s["methods"]
    lines = [f"Items: {s['n_items']} (excluded {s['n_skipped_no_interference']} "
             f"with no interference). Values are mean ± 95% CI.", ""]
    order = {"snr": [b[2] for b in SNR_BUCKETS]}
    titles = {"overall": "Overall", "snr": "By input SNR", "phase": "By mixer phase",
              "noise": "By noise category (a file counts once per category it contains)",
              "interference": "Impulsive vs continuous"}
    for kind in ("overall", "snr", "phase", "interference", "noise"):
        if kind not in s["groups"]:
            continue
        groups = s["groups"][kind]
        names = order.get(kind) or sorted(groups)
        names = [g for g in names if g in groups]
        lines.append(f"### {titles[kind]}")
        lines.append("")
        lines.append("| Group | n | Method | SI-SDR (dB) | PESQ | STOI | eSTOI |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for g in names:
            for m in methods:
                if m not in groups[g]:
                    continue
                e = groups[g][m]
                lines.append(f"| {g} | {e['si_sdr']['n']} | {m} | {fmt(e, 'si_sdr', 2)} | "
                             f"{fmt(e, 'pesq', 2)} | {fmt(e, 'stoi', 3)} | "
                             f"{fmt(e, 'estoi', 3)} |")
        lines.append("")
    if s.get("efficiency"):
        lines.append(f"### Size and speed ({s['device']}, {s['threads']} thread(s), "
                     f"offline PyTorch path)")
        lines.append("")
        lines.append("| Method | Params (total) | Params (trainable) | Real-time factor |")
        lines.append("|---|---:|---:|---:|")
        for m, e in s["efficiency"].items():
            lines.append(f"| {m} | {e['params_total']:,} | {e['params_trainable']:,} | "
                         f"{e['rtf_cpu']:.3f} |")
        lines.append("")
    return "\n".join(lines)


# ===========================================================================
# No-reference evaluation (real recordings)
# ===========================================================================
def eval_real(args, device):
    from tools.dnsmos import DNSMOS
    root = Path(args.real_dir)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"no audio files under {root}")
    dns = DNSMOS(args.dnsmos_model)
    out_dir = Path(args.out)
    loaded = {}
    for ck in args.checkpoints:
        model, cfg, _ = load_model(ck, device)
        loaded[method_name(ck)] = (model, cfg, STFTFrontEnd(cfg.get("n_fft", 512),
                                                            cfg.get("hop_length", 256)).to(device))
    rows = []
    for f in files:
        wav = read_audio(f, 16000)
        outs = {"input": wav}
        if not args.no_wiener:
            outs["wiener"] = wiener_enhance(wav)
        for name, (model, cfg, stft) in loaded.items():
            outs[name] = run_model(model, stft, cfg, wav, device)
        rel = f.relative_to(root)
        for name, y in outs.items():
            if name != "input":
                dst = out_dir / "enhanced" / name / rel.with_suffix(".wav")
                dst.parent.mkdir(parents=True, exist_ok=True)
                peak = float(np.max(np.abs(y))) + 1e-12
                sf.write(dst, y * min(1.0, 0.999 / peak), 16000)
            rows.append({"file": str(rel), "method": name,
                         "duration_sec": round(len(wav) / 16000, 2), **dns(y)})
        print(f"  scored {rel}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dnsmos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = [f"DNSMOS P.835 on {len(files)} real recording(s) (no clean reference; "
             f"1-5 scale, higher is better).", "",
             "| File | Method | SIG | BAK | OVRL |", "|---|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['file']} | {r['method']} | {r['SIG']:.2f} | "
                     f"{r['BAK']:.2f} | {r['OVRL']:.2f} |")
    lines += ["", "| Method | mean SIG | mean BAK | mean OVRL |", "|---|---:|---:|---:|"]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        lines.append(f"| {m} | {np.mean([r['SIG'] for r in rs]):.2f} | "
                     f"{np.mean([r['BAK'] for r in rs]):.2f} | "
                     f"{np.mean([r['OVRL'] for r in rs]):.2f} |")
    md = "\n".join(lines) + "\n"
    (out_dir / "dnsmos.md").write_text(md)
    print("\n" + md)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--eval_root", help="folder from sound_mixer.py (mixed/, target/, csvs/)")
    p.add_argument("--real_dir", help="folder of real recordings (no reference)")
    p.add_argument("--checkpoints", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--no_wiener", action="store_true")
    p.add_argument("--save_audio", action="store_true",
                   help="also write enhanced audio for the reference-based set")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=1,
                   help="CPU threads for the speed measurement")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dnsmos_model", default=None)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.eval_root:
        eval_reference(args, device)
    if args.real_dir:
        eval_real(args, device)
    if not (args.eval_root or args.real_dir):
        p.error("give --eval_root and/or --real_dir")


if __name__ == "__main__":
    main()
