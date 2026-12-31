# Explainable CAN Intrusion Detection via Feature Extraction

This repository contains feature extraction, feature attribution, and classification experiments for **CAN-MIRGU** and **Car-Hacking**. The feature scripts derive timing, payload, and arbitration-ID statistics from CAN frames. The analysis scripts examine how individual features contribute to detection.

## Quick start

Use a dedicated Python environment. Run these commands from the repository root with the input CSVs described in [Data preparation](data/README.md). The datasets are not bundled.

```bash
python -m pip install -r requirements.txt
```

### CAN-MIRGU

```bash
python features/Enhancement-CAN-MIRGU.py
python experiments/can_mirgu/KNN-CAN-MIRGU.py
python analysis/Analysis-CAN-MIRGU.py
```

### Car-Hacking

```bash
python features/Enhancement-Car-Hacking.py
python experiments/car_hacking/KNN-Car-Hacking.py
python analysis/Analysis-Car-Hacking.py
```

The classifier and the analysis script can run independently once the enhanced CSV exists. For the separate CAN-MIRGU payload n-gram experiment, run `python features/n-gram.py`. Its output does not replace the standard enhanced CSV.

## Experiment guide

| Directory | Contents |
| --- | --- |
| [features](features/) | Inter-frame timing, byte statistics, entropy, Hamming weight, ID transitions, rolling statistics, and the optional n-gram variant |
| [analysis](analysis/) | Feature scoring and interpretation with ANOVA, permutation importance, LIME, and SHAP |
| [experiments/can_mirgu](experiments/can_mirgu/) | CNN, CNN-LSTM, KNN, LR, LSTM, MLP, RF, RNN, SVM, TabNet, XGBoost |
| [experiments/car_hacking](experiments/car_hacking/) | CNN, CNN-LSTM, KNN, LR, LSTM, MLP, NB, RF, SVM, TabNet, XGBoost, contrastive learning |

Each script is a standalone experiment. See the [input map](data/README.md#classifier-inputs) before switching models: some read raw frames and others read enhanced features. The former Car-Hacking RNN file was an identical copy of the CAN-MIRGU script and read CAN-MIRGU data. Only the CAN-MIRGU implementation is listed here.

## Interpreting results

Scripts print model-specific metrics and may display plots. Check each script for its split, preprocessing, and averaging conventions before comparing scores. The original entry points still run one experiment each.

## Alternative experiments

The 23 variants formerly embedded in triple-quoted strings are now standalone scripts: [CAN-MIRGU (12)](experiments/can_mirgu/alternatives/) and [Car-Hacking (11)](experiments/car_hacking/alternatives/). They are alternative configurations, not 23 additional models. The CAN-MIRGU contrastive script and the binary-only RNN variant are in the first folder. See the [alternative input map](data/README.md#alternative-inputs).

For example, compare the enhanced KNN entry point above with the raw-frame version below. Prepare the payload in the format each script expects. Settings may also differ between variants, so this is not a controlled feature-only ablation.

```bash
python experiments/can_mirgu/alternatives/KNN-CAN-MIRGU.py
python experiments/car_hacking/alternatives/KNN-Car-Hacking.py
```

The feature scripts compute some per-ID statistics over the supplied file before downstream splitting. For a strictly held-out evaluation, fit aggregate features on training data only and keep evaluation data separate. The dependency list describes imports, not a frozen reproduction environment.
