#!/usr/bin/env python
"""Prepare WESAD windows at a common 8-Hz grid; no upsampling to 700 Hz."""
import argparse, pickle, sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
sys.path.insert(0, str(Path(__file__).parent))
from tscl.common import save_json

# WESAD chest signals (700 Hz): ACC xyz, ECG, EMG, EDA, Temp, Resp.
# Wrist: ACC xyz (32 Hz), BVP (64 Hz), EDA (4 Hz), TEMP (4 Hz).
# All channels are resampled to 8 Hz. This is a modelling choice, not a claim that
# every source sensor intrinsically samples at 8 Hz.
CHANNELS = [
 ("chest","ACC",3,700), ("chest","ECG",1,700), ("chest","EMG",1,700),
 ("chest","EDA",1,700), ("chest","Temp",1,700), ("chest","Resp",1,700),
 ("wrist","ACC",3,32), ("wrist","BVP",1,64), ("wrist","EDA",1,4), ("wrist","TEMP",1,4)
]
TARGET_HZ=4
WINDOW_SECONDS=10
STRIDE_SECONDS=5
# WESAD labels: 0=transient, 1=baseline, 2=stress, 3=amusement, 4=meditation.
# Main binary task: stress (2) vs baseline (1). Other labels are excluded.
def to_8hz(arr, src_hz, target_hz=TARGET_HZ):
    arr=np.asarray(arr)
    if arr.ndim==1: arr=arr[:,None]
    # rational resampling
    from fractions import Fraction
    frac=Fraction(target_hz, src_hz).limit_denominator(1000)
    return resample_poly(arr, frac.numerator, frac.denominator, axis=0).astype(np.float32)

def extract_subject(pkl):
    with open(pkl,"rb") as f: obj=pickle.load(f, encoding="latin1")
    sig=obj["signal"]; labels=np.asarray(obj["label"]).reshape(-1)
    streams=[]
    for side,key,nch,sr in CHANNELS:
        a=np.asarray(sig[side][key])
        if a.ndim==1: a=a[:,None]
        if a.shape[1] != nch and a.shape[0] == nch: a=a.T
        if a.shape[1] != nch:
            raise ValueError(f"{pkl.name}: unexpected {side}.{key} shape {a.shape}")
        streams.append(to_8hz(a,sr))
    # WESAD labels are typically aligned to chest 700-Hz stream; resample labels by
    # nearest index, never treat the resampled signal rate as the original label rate.
    n=min(len(s) for s in streams)
    streams=[s[:n] for s in streams]
    # map original labels to target indices from 700-Hz timebase
    label8=labels[np.minimum((np.arange(n)*700/TARGET_HZ).astype(int), len(labels)-1)]
    x=np.concatenate(streams,axis=1)
    return x,label8

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="directory containing WESAD/S*/S*.pkl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--window", type=int, default=WINDOW_SECONDS)
    ap.add_argument("--stride", type=int, default=STRIDE_SECONDS)
    ap.add_argument("--forecast-horizon", type=int, default=0,
                    help="seconds after the input window ends; 0 means same-window state classification")
    ap.add_argument("--guard-seconds", type=int, default=30,
                    help="exclude input/target windows within this guard around protocol label transitions for horizon>0")
    args=ap.parse_args()
    inp=Path(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    files=sorted(inp.rglob("S*.pkl"))
    if not files: raise SystemExit(f"No WESAD S*.pkl files found under {inp}")
    xs=[]; ys=[]; subs=[]; source_files=[]; starts=[]; ends=[]; target_starts=[]; target_ends=[]
    win=args.window*TARGET_HZ; stride=args.stride*TARGET_HZ
    for p in files:
        sid=p.stem
        x,lab=extract_subject(p)
        transitions=np.where(lab[1:] != lab[:-1])[0]+1
        horizon_samples=args.forecast_horizon*TARGET_HZ
        guard_samples=args.guard_seconds*TARGET_HZ
        for start in range(0, len(x)-win+1, stride):
            end=start+win
            target_start=end+horizon_samples if args.forecast_horizon>0 else start
            target_end=target_start+win
            if target_end>len(x): continue
            # Input must be a stable protocol state; target must also be stable.
            yin=lab[start:end]; yfuture=lab[target_start:target_end]
            if not np.all(yin==yin[0]) or not np.all(yfuture==yfuture[0]): continue
            if int(yin[0]) not in (1,2) or int(yfuture[0]) not in (1,2): continue
            if args.forecast_horizon>0:
                # Guard both observed and target windows around protocol transitions.
                if np.any((transitions >= start-guard_samples) & (transitions <= end+guard_samples)): continue
                if np.any((transitions >= target_start-guard_samples) & (transitions <= target_end+guard_samples)): continue
            xs.append(x[start:end]); ys.append(1 if int(yfuture[0])==2 else 0)
            subs.append(sid); source_files.append(str(p.resolve())); starts.append(start/TARGET_HZ); ends.append(end/TARGET_HZ)
            target_starts.append(target_start/TARGET_HZ); target_ends.append(target_end/TARGET_HZ)
        print(f"{sid}: source samples={len(lab)}, windows so far={len(xs)}")
    if not xs: raise SystemExit("No eligible windows; inspect WESAD paths/label alignment.")
    np.savez_compressed(out/"wesad_windows.npz",
        X=np.stack(xs).astype(np.float32), y=np.asarray(ys,np.int64),
        subject=np.asarray(subs), source_file=np.asarray(source_files), start_s=np.asarray(starts), end_s=np.asarray(ends),
        target_start_s=np.asarray(target_starts), target_end_s=np.asarray(target_ends),
        channel_names=np.asarray([f"{s}_{k}_{i}" for s,k,n,_ in CHANNELS for i in range(n)]),
        sample_rate=np.asarray(TARGET_HZ))
    save_json({"dataset":"WESAD","source_files":[str(p) for p in files],
        "target_hz":TARGET_HZ,"window_seconds":args.window,"stride_seconds":args.stride,
        "task":"stress (label 2) vs baseline (label 1)",
        "forecast_horizon_seconds":args.forecast_horizon,
        "transition_guard_seconds":args.guard_seconds if args.forecast_horizon>0 else 0,
        "target_definition":"future protocol label after observed window" if args.forecast_horizon>0 else "same-window protocol state",
        "excluded_labels":[0,3,4,5,6,7],
        "channels":[{"side":s,"key":k,"channels":n,"original_hz":sr} for s,k,n,sr in CHANNELS]},
        out/"wesad_metadata.json")
    print(f"Wrote {len(xs)} windows, X={np.stack(xs).shape} to {out}")
if __name__=="__main__": main()
