# Glioma follow-up MRI -> Findings + Impression (MU-Glioma-Post)

Run order: see `run_all.sh`. Each script prints what it does; `01`/`02` are CPU only,
`03`/`04` need a GPU (>=16 GB for the defaults; use `--load_4bit` or a smaller `--bs`
if you run out of memory; `--size 96` shrinks everything).

Before step 1, check three things:
1. `LABEL_ID` in `common.py` matches the integers in your masks (step 1 prints the label histogram into `work/stats/*.json`).
2. Left/right: open 2-3 cases in ITK-SNAP, compare the "R" marker with the `side` in `work/stats/<case>.json`.
3. Folder layout is `PatientID_XXXX/Timepoint_N/` with `*t1n*`, `*t1c*`, `*t2w*`, `*t2f*`, `*tumorMask*` NIfTI files; otherwise edit `discover()` in `01_preprocess.py`.

Important: the targets are SILVER-STANDARD reports generated from the masks (the dataset has no
radiology reports). Do not claim radiologist-level report quality from these numbers.
