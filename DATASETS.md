# Datasets

This repository does not redistribute raw or processed data.

## Main Dataset: CICAPT-IIoT

Role in the paper:

- main provenance-native accepted-side false-trust evaluation,
- multi-resolution diagnostic source,
- QRKW/QSTW operating-point and robustness evaluation.

Expected local path:

```text
data/raw/CICAPT-IIOT/
```

The preprocessing scripts expect the publicly released CICAPT-IIoT material,
including network traffic files, provenance logs, and attack/provenance metadata
when available.

Relevant scripts:

```text
experiments/preprocess_cicapt_iiot.py
experiments/preprocess_cicapt_provenance.py
experiments/preprocess_cicapt_event_windows.py
experiments/build_cicapt_native_focus_sets.py
experiments/qrkw_remake_eval.py
experiments/cicapt_native_source_label_eval.py
experiments/qstw_native_witness_stack_eval.py
```

## External Stress-Test Dataset: CICIoT2023

Role in the paper:

- external network-only generalization/stress-test,
- category-wise accepted-side residual separability analysis,
- boundary check for claims that depend on temporal/provenance structure.

Expected local path:

```text
data/raw/CICIoT2023/
  train/train.csv
  test/test.csv
  validation/validation.csv
```

The column audit should be run before evaluation:

```bash
python -m experiments.audit_ciciot2023_columns
```

If timestamp or reliable flow order is unavailable, QSTW should be reported only
as a supplementary row-order stress-test rather than as a temporal claim.

## Legacy Debug Data

AIS-style maritime data were used during early development and regression
debugging. They are not required for the current paper-facing CICAPT-IIoT and
CICIoT2023 workflows, and they are not included in this code package.
