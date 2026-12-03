# TSCL HPC implementation (WESAD + SWELL-KW)

This package is a reproducible starting implementation, not a claim that all SWELL-KW
modalities are already aligned or that precise physiological stress onsets are known.
It addresses subject-independent evaluation, fair train/fine-tune comparisons,
statistical reporting, and identity leakage auditing.

## 1. HPC setup

Assumes the existing environment at `/home/u64721/envs/tscl` and Slurm partition `aiq`
with GPU request `--gres=gpu:1g.18gb:1`. Do not install old TMSi `requirements_Linux.txt`
over the existing PyTorch environment.

```bash
cd ~/data
unzip -o tscl_hpc_implementation.zip
cd tscl_hpc_implementation
source /home/u64721/envs/tscl/bin/activate
python -m pip install -r requirements.txt
```

Run the quick CPU-only reader smoke test first on one recording (use a short duration):

```bash
python extract_swell_poly5.py \
  --zip "$HOME/data/swell-kw/0_SWELL.zip" \
  --out data/swell_smoke --target-hz 8 --max-seconds 30
```

Check the manifest, signal ranges, and descriptors before processing the whole archive.

## 2. WESAD

Expected files: `~/datasets/WESAD/WESAD/S2/S2.pkl` etc.

```bash
python prepare_wesad.py --input "$HOME/datasets/WESAD/WESAD" --output data/wesad
```

WESAD stream rates are kept explicit: chest signals are 700 Hz, wrist ACC 32 Hz,
wrist BVP 64 Hz, wrist EDA/TEMP 4 Hz. All are anti-aliased/resampled to 4 Hz; this
does not upsample the full dataset to 700 Hz. The default task is stress label 2 vs
baseline label 1. Mixed-label windows and other labels are excluded. Windows are 10 s
with 5 s stride. By default this is same-window stress-state classification, not an onset forecast. To
run a protocol-label forecasting experiment, set a horizon and guard interval:

```bash
python prepare_wesad.py --input "$HOME/datasets/WESAD/WESAD" \\
  --output data/wesad_h60 --window 10 --stride 5 \\
  --forecast-horizon 60 --guard-seconds 30
python train.py --data data/wesad_h60/wesad_windows.npz \\
  --out results/wesad_h60 --epochs 30 --pretrain-epochs 20
```

Here the target is the WESAD protocol label in a future 10-second window starting
60 seconds after the observed window ends. The guard excludes windows near label
transitions. This is protocol-state forecasting, **not** proof of an individually
annotated physiological stress onset. Repeat for several horizons and report each
separately.

Submit:

```bash
sbatch run_wesad.slurm
```

For a small smoke test before full training:

```bash
python prepare_wesad.py --input "$HOME/datasets/WESAD/WESAD" --output data/wesad_smoke --window 10 --stride 10
python train.py --data data/wesad_smoke/wesad_windows.npz --out results/smoke --epochs 1 --pretrain-epochs 1 --max-folds 2
```

## 3. SWELL-KW: raw Poly5 v2.04 physiology

```bash
python extract_swell_poly5.py \
  --zip "$HOME/data/swell-kw/0_SWELL.zip" \
  --out data/swell_raw --target-hz 8
```

The reader uses the layout validated on `pp2_19-9-2012_c1.S00`: 218-byte v2.04
header, 16 descriptors of 136 bytes, 86-byte block headers, and 8 interleaved float32
channels with 2032 samples/block. It checks finite values and truncation. **Do not infer
physiological meaning from generic `(Lo) E` / `(Hi) E` / `(Lo) A` names.** The parser
preserves descriptor metadata; sensor mapping/calibration must be verified against the
SWELL-KW documentation. A file that does not fit this layout is logged as an error.

The script writes `data/swell_raw/swell_poly5_manifest.csv`. Join this with the official
`SWELL-KW - overview available data.xlsx` using participant and verified block/session
mapping, then save `data/swell_label_manifest.csv` with these required columns:

- `file`: path to an extracted NPZ file, e.g. `data/swell_raw/pp2_19-9-2012_c1.S00.npz`
- `subject`: participant ID, e.g. `pp2`
- `condition`: verified `N`, `T`, or `I` label from the overview/protocol

Do not assume `c1` means N/T/I unless the official documentation confirms it. If the
overview indicates a missing modality or failed recording, exclude it or represent it
with an explicit mask; do not silently replace it with zeros and treat those as real data.

```bash
python make_swell_windows.py \
  --manifest data/swell_label_manifest.csv \
  --out data/swell/swell_windows.npz \
  --task T_vs_N --window 30 --stride 15 --target-hz 8
python train.py --data data/swell/swell_windows.npz --out results/swell \
  --epochs 30 --pretrain-epochs 20
```

This initial SWELL training pipeline uses the verified raw physiological streams only.
To inventory the archive and preview the exact FaceReader/event/workbook formats, run:

```bash
python inspect_swell_archive.py --zip "$HOME/data/swell-kw/0_SWELL.zip"
```

Facial expression minute files, body posture, and computer interaction/event logs are
not silently treated as aligned input. They need parsing and timestamp alignment using
the real file headers and overview availability table before being fused. The supplied
code includes an archive inventory utility, but it does not claim a fully validated
multimodal SWELL fusion pipeline without inspecting these actual headers and confirming
timestamp semantics. This avoids inventing alignment or treating missing sensors as zeros.

## 4. Subject-independent protocol and leakage

`train.py` uses Leave-One-Subject-Out (LOSO) folds. Overlapping windows from a subject
never cross the train/test boundary. Scaling statistics are fit only on training
subjects per fold. The compared methods are:

1. random initialization + end-to-end supervised training;
2. TSCL adjacent-temporal-positive pretraining on training-subject windows only, followed
   by end-to-end fine-tuning on those same training subjects;
3. matched instance-contrastive pretraining + the same end-to-end fine-tuning budget;
4. a frozen linear probe on the TSCL representation, evaluated before fine-tuning.

The TSCL arm uses adjacent same-subject, same-recording, same-label windows as positive
pairs when valid temporal neighbors exist; it does not pair across recording or label
boundaries. The package also trains a matched instance-contrastive baseline using two
augmentations of the same window, plus a supervised-from-scratch model. This directly
tests whether temporal-neighborhood positives add value over instance positives, but it
is not an exact reimplementation of TS2Vec, TS-TCC, or CLOCS. For publication, compare
against official/reproduced TS-TCC/CLOCS/TS2Vec code under identical folds, preprocessing,
and fine-tuning budgets; document all deviations.

An identity probe is saved as a diagnostic. Its random window split can overestimate
identity decoding, so it is not a definitive leakage test. Add a subject/session-grouped
identity probe and report whether stress prediction persists under LOSO. A closed-set
identity classifier cannot classify an entirely unseen subject ID; evaluate identity
decoding using held-out windows from identities represented in training, separately from
the LOSO stress experiment.

## 5. Statistical reporting

Export one result per held-out subject and method, not per window, then use:

```bash
python stats.py --csv results/subject_level_scores.csv \
  --subject subject --a tscl_finetuned --b supervised \
  --metric balanced_accuracy
```

Report mean and standard deviation across held-out subjects, subject-level bootstrap
95% CIs, paired Wilcoxon tests, paired effect sizes, and per-subject plots/tables. Avoid
treating windows as independent replicates. Correct for multiple comparisons if testing
many methods/datasets/horizons.

`train.py` emits `subject_level_scores.csv` with one row per held-out subject and
flattened method/metric columns. Example paired comparison:

```bash
python stats.py --csv results/wesad/subject_level_scores.csv \\
  --subject subject --a tscl_finetuned_balanced_accuracy \\
  --b supervised_balanced_accuracy
```

Do not duplicate subjects to create artificial sample size.

## 6. Onset/anticipation claims

WESAD labels are protocol states; SWELL-KW uses task/block conditions (neutral, time
pressure, interruption). They do not automatically provide precise individual physiological
stress-onset timestamps. The default scripts perform state/block classification and discard
mixed-label WESAD windows. They do not report “anticipation” metrics.

For a defensible forecast experiment:
- define target as a future protocol label at horizon H (e.g. 30/60/120 s), using only
  windows ending before the target time;
- use the official protocol event time, not a timestamp inferred from physiology;
- exclude a guard interval around transitions (e.g. 30 s) and report sensitivity analysis;
- call the target protocol-transition forecasting unless independently annotated stress
  onset is available;
- evaluate with LOSO and subject-level metrics, including lead-time/horizon curves.

## 7. Multimodal SWELL-KW extension

To claim full multimodal fusion, each modality needs a documented timestamp, label, and
missingness mask. Recommended separate branches:
- raw physiology: verified Poly5 channels after sensor mapping/calibration;
- facial expressions: minute-level FaceReader values, parsed with original timestamps;
- body posture: Kinect/posture features only where overview confirms availability;
- computer interaction: event features aggregated into fixed time bins, retaining event
  counts/categories rather than using `Content-features` event types as stress labels.

Align to a common low-rate grid (e.g. 1 Hz or 1-minute grid based on available timestamps)
using causal aggregation only for forecasting. Do not upsample low-rate behavioral signals
to high frequency and imply new information. Fuse modality embeddings with explicit
availability masks. The current supplied implementation is a validated raw-physiology
ingestion path plus WESAD training pipeline; a fully tested multimodal SWELL parser cannot
be asserted without inspecting representative files and confirming timestamp semantics.

## 8. Reproducibility checklist

Save exact commit/hash, environment (`python -m pip freeze`), subject split list, random
seed, resampling ratios, window/stride, label mapping, missingness policy, and baseline
training budget. Never tune on held-out subjects. Run several seeds and report subject-level
uncertainty.
