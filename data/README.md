# Data preparation

Place local CSVs in this directory. File names and column names are case-sensitive. Use prepared, labeled files; these scripts do not convert raw capture files.

| Feature script | Input | Output |
| --- | --- | --- |
| Enhancement-CAN-MIRGU.py | CAN-MIRGU.csv | enhanced_CAN-MIRGU.csv |
| Enhancement-Car-Hacking.py | Car-Hacking.csv | enhanced-Car-Hacking.csv |
| n-gram.py | CAN-MIRGU.csv | enhanced_CAN-MIRGU-n-gram.csv |

Keep frames in their original sequence. The extractors use numeric `Timestamp`, `Arbitration_ID`, and a contiguous, even-length hexadecimal payload such as `01AF000000000000` in `DATA` (CAN-MIRGU) or `Data` (Car-Hacking). Keep the `Class` label for classification and analysis. Preserve leading zeros. Rerunning an extractor replaces its output.

## Classifier inputs

These files are used by the default entry points. Alternative scripts are listed separately below.

| Dataset | File under data/ | Consumers |
| --- | --- | --- |
| CAN-MIRGU | CAN-MIRGU.csv | CNN, LR, LSTM, RNN, XGBoost |
| CAN-MIRGU | enhanced_CAN-MIRGU.csv | Analysis, CNN-LSTM, KNN, MLP, RF, SVM, TabNet |
| Car-Hacking | Car-Hacking.csv | Feature extraction |
| Car-Hacking | enhanced-Car-Hacking.csv | Analysis, KNN, SVM, TabNet |
| Car-Hacking | Fin_host_session_submit_S.csv | CNN, CNN-LSTM, LR, LSTM, NB, RF |
| Car-Hacking | enhanced_can_dataset.csv | MLP, XGBoost, contrastive learning |

- CAN-MIRGU CNN-LSTM, MLP, RF and SVM also read `Interface` and `Flag`. KNN needs `id_total_count`; the CAN-MIRGU extractor adds it when absent.
- Some raw classifiers split payloads on whitespace (for example, `01 AF 00 00 00 00 00 00`). Check the expected representation before running those models. A contiguous hex string is not equivalent to eight whitespace-separated bytes.
- The last two Car-Hacking files are separate inputs from the original experiments, not outputs of the standard extractor. Do not assume equivalent rows or labels based on file names alone.

## Alternative inputs

| Dataset | File under data/ | Scripts in `alternatives/` |
| --- | --- | --- |
| CAN-MIRGU | CAN-MIRGU.csv | CNN-LSTM, contrastive learning, KNN, MLP, RF, RNN (binary only), SVM, TabNet |
| CAN-MIRGU | enhanced_CAN-MIRGU.csv | CNN, LR, LSTM, XGBoost |
| Car-Hacking | Car-Hacking.csv | KNN, SVM |
| Car-Hacking | Fin_host_session_submit_S.csv | MLP, TabNet, XGBoost |
| Car-Hacking | enhanced_can_dataset.csv | CNN, CNN-LSTM, LR, LSTM, NB, RF |

For the raw KNN variants use space-separated hex bytes, not the contiguous hex strings expected by the feature extractors. Keep the original files and prepare separate input copies as needed.
