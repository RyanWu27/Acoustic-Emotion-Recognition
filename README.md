# Acoustic-Emotion-Recognition
Speech emotion recognition using frame-level acoustic features and LSTM networks without relying on linguistic content.

## Introduction

Speech recognition systems usually turn audio into text, and in doing so they discard how something was said: pitch, loudness, voice quality and timing. The same sentence can sound angry, sad or happy depending on these cues alone. This project asks how well a model can recognize emotion from **acoustic features only**, with no access to the words, and how well it generalizes to **speakers it has never heard**.

Each recording is classified into one of six emotions: anger, disgust, fear, happy, neutral and sad. The main model is an LSTM that reads 25 eGeMAPS acoustic features per 10 ms frame in temporal order. We compare it with:

- an **SVM baseline** on 88 utterance-level statistics of the same features, which keep no temporal order; and
- a **temporal shuffling** experiment, where the LSTM is trained and tested on recordings whose frames are randomly reordered, to measure how much the order of frames matters.

All models use the same speaker-independent split, and macro-F1 is the main metric.

## Data

We use the audio portion of **CREMA-D** (Crowd-sourced Emotional Multimodal Actors Dataset) [Cao et al., 2014], downloaded from its official repository [CheyneyComputerScience/CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D).

- **7,442** recordings from **91 actors** (IDs `1001`–`1091`), all mono WAV at 16 kHz
- Actors read the same **12 sentences** in every emotion, so the words themselves do not reveal the label. The model has to rely on *how* something is said, not *what* is said.
- Durations range from **1.27 s to 5.00 s** (median 2.50 s), which gives roughly 127–500 feature frames per recording at a 10 ms frame shift.
- **6 emotion classes**:

  | Code | Emotion | Label | Recordings |
  |------|---------|-------|-----------:|
  | ANG  | Anger   | 0 | 1,271 |
  | DIS  | Disgust | 1 | 1,271 |
  | FEA  | Fear    | 2 | 1,271 |
  | HAP  | Happy   | 3 | 1,271 |
  | NEU  | Neutral | 4 | 1,087 |
  | SAD  | Sad     | 5 | 1,271 |

  Neutral has fewer recordings than the other classes, so we report macro-F1 as the main metric alongside accuracy.

CREMA-D has no separate label file. Each label is encoded in the file name `ActorID_Sentence_Emotion_Intensity.wav`. For example, `1001_DFA_ANG_XX.wav` is actor 1001 reading sentence DFA in anger. We use the emotion field as the label and ignore the intensity field.

These labels are the **intended emotion** the actor was asked to portray, not the actor's actual emotional state. The task is therefore to recognize the portrayed emotion category.

The audio is not stored in this repository. The preprocessing pipeline downloads it into `data/original_data/`.

CREMA-D is released under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

## Data Preprocessing

Requires Python 3 and an internet connection. Missing packages (`numpy`, `pandas`, `soundfile`, `opensmile`) are installed automatically. To run the whole pipeline:

```bash
python preprocessing/run_all.py
```

It runs three scripts in order and stops at the first one that fails.

### Step 1: Download, label, check and split (`step1_download_split.py`)

1. **Download**: fetch all 7,442 WAV files from the official repository. This step is skipped if they are already in `data/original_data/`.
2. **Label**: parse the actor ID and emotion from each file name.
3. **Check the audio**: every file must be readable, non-empty, 16 kHz and mono. The pipeline stops if any file is not.
4. **Speaker-independent (actor-wise) split**: split the **actors**, not the recordings, 70 / 15 / 15 into train / validation / test, shuffled with seed 42. That gives **63 / 14 / 14 actors**. All recordings of one actor go to the same split, so validation and test contain only speakers the model has never heard. Random splits that share speakers across sets give overly optimistic results on CREMA-D [Kumari et al., 2026].

Outputs:
- `data/metadata.csv`: one row per recording, with `filename`, `actor`, `label`, `duration`, `split`, and `n_frames` (added in Step 2).
- `data/splits/splits.txt`: the actor IDs in each split.

### Step 2: Frame-level features for the LSTM (`step2_lstm_features.py`)

- Extract the **eGeMAPSv02 Low-Level Descriptors** [Eyben et al., 2016] with [openSMILE](https://audeering.github.io/opensmile-python/): **25 acoustic features every 10 ms**. These cover prosody (pitch, loudness), voice quality (jitter, shimmer, HNR), and spectral features (formants, spectral slope, MFCC 1–4, and others).
- Each recording is saved as a `[n_frames, 25]` array in `data/features/lld/<filename>.npy`.
- **Normalization**: compute the per-feature mean and standard deviation over all frames of the **training set only**, saved as `lld_mean.npy` and `lld_std.npy`. The LSTM data loader applies these statistics to all three splits, so validation and test data never influence preprocessing.
- The whole recording is used, including any leading or trailing silence. No voice-activity detection or trimming is applied.
- Sequences keep their original length. At training time, each batch is zero-padded to its longest sequence, and `pack_padded_sequence` ensures the LSTM never reads the padded frames.

### Step 3: Utterance-level features for the SVM baseline (`step3_svm_features.py`)

- Extract the **eGeMAPSv02 Functionals** with openSMILE: **88 statistics per recording**, such as means, standard deviations and percentiles of the low-level descriptors. They summarize the whole recording and keep no temporal order.
- Saved to `data/features/functionals/functionals.csv`: one row per recording, with `filename` followed by the 88 features.
- **Normalization**: per-feature mean and standard deviation from the training set only, saved to `functionals_norm.csv`. `svm/svm_input.py` applies them to all three splits.

### Resulting directory layout

```
data/
├── original_data/            # 7,442 raw .wav files
├── metadata.csv              # labels, actors, durations, splits, frame counts
├── splits/splits.txt         # actor IDs per split
└── features/
    ├── lld/*.npy             # [n_frames, 25] per recording (LSTM)
    ├── lld_mean.npy, lld_std.npy
    └── functionals/
        ├── functionals.csv       # filename + 88 features per recording (SVM)
        └── functionals_norm.csv
```

## Model

### LSTM (main model)

![LSTM architecture: 25-dimensional frame features feed a 2-layer LSTM; the final state of layer 2 goes through a linear layer to six emotion scores](figures/lstm_architecture.svg)

The model reads the normalized 25-dimensional feature vectors one frame at a time, in the order they occur in the recording. After the last real frame, the final hidden state of the top LSTM layer summarizes the whole recording and a linear layer maps it to scores for the six emotions. The highest score is the prediction. Padded frames are never read, because batches are packed with `pack_padded_sequence`.

We chose an LSTM because recordings have different lengths (about 127–500 frames) and emotion is expressed partly through how pitch, loudness and voice quality change over time. The LSTM's gates help it keep information from earlier frames across these sequences.

| Layer | Parameters |
|---|---:|
| LSTM layer 1 (input 25, hidden 64) | 23,296 |
| LSTM layer 2 (input 64, hidden 64) | 33,280 |
| Linear (64 → 6) | 390 |
| **Total** | **56,966** |

For an LSTM with input size `I` and hidden size `H`, the four gates each have input weights, hidden-state weights and biases. The parameter count is `4HI + 4H² + 8H`: `4 × 64 × 25 + 4 × 64 × 64 + 8 × 64 = 23,296` for layer 1, and `4 × 64 × 64 + 4 × 64 × 64 + 8 × 64 = 33,280` for layer 2. The linear layer has `64 × 6 + 6 = 390` weights and biases. The total is therefore `23,296 + 33,280 + 390 = 56,966` trainable parameters.

Dropout 0.5 is applied between the two LSTM layers. Implementation: `lstm/lstm_train_and_validate.py` (`EmotionLSTM`).

### SVM (baseline)

A support vector machine (`sklearn.svm.SVC`) on the 88 eGeMAPS functionals of each recording. These statistics summarize the whole recording but keep no temporal order. The kernel and its parameters are selected on the validation set (see [Training](#training)). Implementation: `svm/svm.py`.

### Example predictions (LSTM, test set)

| Recording | True | Predicted | Predicted probabilities |
|---|---|---|---|
| `1002_IEO_FEA_HI` | Fear | **Fear** ✓ | FEA 0.98, HAP 0.01, SAD 0.01, others 0.00 |
| `1002_DFA_ANG_XX` | Anger | **Fear** ✗ | FEA 0.45, HAP 0.24, DIS 0.15, ANG 0.14, SAD 0.02, NEU 0.00 |

The first recording is a high-intensity fear portrayal, and the model is confident and correct. The second is an anger portrayal with unspecified intensity. The model spreads its probability over several high-arousal emotions and picks fear. This reflects a wider pattern in the results: emotions with similar arousal are often confused with each other. Both examples come from `lstm/outputs/test/run2_test_summary.txt`.

## Training

All models are trained on the 63 training actors only. Hyperparameters are chosen by **validation macro-F1** on the 14 validation actors. The reported final metrics come from the saved final evaluation outputs on the held-out test set.

### LSTM

- Loss: cross-entropy. Optimizer: Adam. Training and validation batch size 32; test evaluation batch size 64.
- Early stopping: the final LSTM training uses at most 200 epochs. Training stops when validation macro-F1 has not improved for 20 epochs, and the checkpoint with the best validation macro-F1 is kept. The patience used for run1 is not directly preserved in the available Git history.
- Seed 42 for all random number generators.

Tuning was done in three sweeps (`lstm/outputs/run1`–`run3`; see `tuning_results.csv` in each). The table lists each unique configuration; exact repeats use the last training record.

| Last run | Hidden | Layers | LR | Dropout | Batch size | Epochs | Best val macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| run2 (repeat) | 64 | 1 | 1e-3 | 0.0 | 32 | 74 | 0.506 |
| run1 | 32 | 1 | 1e-3 | 0.0 | 32 | 63 | 0.325 |
| run1 | 128 | 1 | 1e-3 | 0.0 | 32 | 50 | 0.484 |
| run1 | 64 | 1 | 3e-4 | 0.0 | 32 | 22 | 0.168 |
| run1 | 64 | 1 | 1e-3 | 0.0 | 64 | 82 | 0.493 |
| run2 (repeat) | 64 | 2 | 1e-3 | 0.0 | 32 | 24 | 0.160 |
| run2 (repeat) | 64 | 2 | 1e-3 | 0.3 | 32 | 91 | 0.521 |
| run2 | 64 | 2 | 1e-3 | 0.5 | 32 | 123 | **0.540** ← final model |
| run2 | 128 | 2 | 1e-3 | 0.5 | 32 | 67 | 0.509 |
| run3 | 64 | 2 | 1e-3 | 0.6 | 32 | 95 | 0.544 |
| run3 | 64 | 2 | 1e-3 | 0.7 | 32 | 87 | 0.519 |
| run3 | 96 | 2 | 1e-3 | 0.6 | 32 | 89 | 0.551 |
| run3 | 128 | 2 | 1e-3 | 0.7 | 32 | 74 | 0.535 |
| run3 | 64 | 2 | 2e-3 | 0.5 | 32 | 100 | 0.523 |

Run2 repeated three run1 configurations: 64/1/0.001/dropout 0 with batch 32, 64/2/0.001/dropout 0, and 64/2/0.001/dropout 0.3. Each ran 10 more epochs in run2, while its best validation macro-F1 stayed exactly the same. The `lr=0.0003` configuration appears only in run1 and was not retested in run2. The run1 patience value is not directly preserved in the available Git history; run2 and run3 use patience 20.

As a post-hoc stability check, the highest five-consecutive-epoch validation macro-F1 averages were 0.532681 for run2/config 3, 0.531735 for run3/config 2, and 0.530691 for run3/config 0. These averages were not the historical checkpoint-selection criterion; the training code selected the highest single-epoch validation macro-F1.

In run1, two configurations (2 layers without dropout, and lr 3e-4) performed poorly: their validation macro-F1 stayed near 0.16, and early stopping ended them after 14 and 22 epochs. Adding dropout was associated with better validation results in these sweeps, but the experiments do not isolate a causal effect.

Our **final model is run2's best configuration** (2 layers, hidden 64, dropout 0.5), whose checkpoint `lstm/outputs/run2/model_3.pt` was selected at epoch 103 after reaching the best validation macro-F1 (0.540). The test evaluation uses this checkpoint. The temporal shuffling experiment trains a separate model from scratch using the same configuration, training seed 42, and a fixed per-recording permutation seed 2026. The run3 sweep is reported for completeness. Its best configuration (hidden 96, dropout 0.6) scored about one point higher on validation (0.551), a gap that a single training seed cannot reliably separate from noise. The run3 models were not evaluated on the test set.

| Loss | Validation macro-F1 |
|---|---|
| ![LSTM loss curve](lstm/outputs/run2/loss_curve.png) | ![LSTM validation macro-F1](lstm/outputs/run2/f1_curve.png) |

At the selected epoch, training loss is 0.45 and validation loss is 1.76. Validation loss rises long before validation macro-F1 stops improving, so the model overfits the training speakers.

### SVM

We tried 12 configurations: a linear kernel with C ∈ {0.1, 1, 10}, and an RBF kernel with C ∈ {0.1, 1, 10} and γ ∈ {scale, 0.01, 0.1}. The **linear kernel with C = 10** had the best validation macro-F1 (0.532). RBF kernels with γ = 0.1 did much worse (0.16–0.41). Results are in `svm/outputs/svm_results.json`.

### Shuffled LSTM

The temporal shuffling model uses exactly the final LSTM configuration, training seed and early stopping. The only difference is that the frames of every recording are shuffled with a fixed permutation per recording (permutation seed 2026), in the training, validation and test sets alike. Its best validation macro-F1 was 0.512, reached at epoch 61. Implementation: `lstm/temporal_shuffling.py`.

## Results

Test set: 14 unseen actors, 1,147 recordings.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| SVM (88 functionals, linear, C = 10) | **0.511** | **0.511** |
| LSTM (frames in order) | 0.493 | 0.502 |
| LSTM (frames shuffled) | 0.485 | 0.484 |

For six balanced classes, uniform-random chance accuracy is 1/6 ≈ 0.167. Chance Macro-F1 is not a universal fixed number: it depends on the true and predicted class distributions; under a balanced uniform-random classifier its expected value is also roughly 0.167. Per-class F1 on the test set:

| Model | ANG | DIS | FEA | HAP | NEU | SAD |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 0.69 | 0.40 | 0.42 | 0.52 | 0.47 | 0.56 |
| LSTM (ordered) | 0.68 | 0.42 | 0.40 | 0.51 | 0.53 | 0.47 |
| LSTM (shuffled) | 0.69 | 0.37 | 0.43 | 0.42 | 0.46 | 0.54 |

![Test macro-F1 comparison](comparison/outputs/macro_f1_comparison.png)

![Test accuracy comparison](comparison/outputs/accuracy_comparison.png)

![Confusion matrices](comparison/outputs/confusion_matrix_comparison.png)

The confusion matrices use rows for true labels and columns for predicted labels, in the fixed order ANG, DIS, FEA, HAP, NEU, SAD.

**What the results show:**

- **Acoustic features alone carry substantial emotional information.** All three models reach about three times chance level on speakers they have never heard, without any access to the words.
- **The LSTM does not beat the SVM.** The frame-level LSTM is 0.9 points of macro-F1 below the SVM on utterance-level statistics. With 63 training speakers, a simple linear model on well-designed summary features is a strong baseline.
- **Frame order may help in this setup.** Shuffling the frames lowers the LSTM's test macro-F1 from 0.502 to 0.484 and its validation macro-F1 from 0.540 to 0.512. However, this comparison uses one ordered run, one shuffled training run and one permutation seed, so it is evidence under this protocol rather than a definitive causal conclusion.
- **Anger is the easiest emotion** for every model (F1 ≈ 0.68–0.69). Class difficulty is not identical across models: disgust is low for all three models, fear is low for SVM and ordered LSTM, while shuffled LSTM has its lowest F1 on disgust and happy. The ordered LSTM over-predicts fear: it labels 192 recordings of other emotions as fear (precision 0.34), mostly sad (55), happy (49) and disgust (38). Fear and sad are confused in both directions (51 and 55 recordings).

These differences come from a single training seed and one speaker split, and they are small: one point of accuracy is about 11 test recordings. No statistical significance testing was performed, so the results should be read as observed trends rather than statistically significant differences.

## How to Run

Run all commands from the repository root. Python 3 is required. Install the dependencies:

```bash
pip install numpy pandas soundfile opensmile torch scikit-learn matplotlib
```

| Step | Command | Output |
|---|---|---|
| 1. Download data, extract features | `python preprocessing/run_all.py` | `data/` |
| 2. Tune and train the LSTM | `python -m lstm.lstm_train_and_validate` | new `lstm/outputs/runN/` |
| 3. Test the LSTM | `python -m lstm.lstm_test` | `lstm/outputs/test/` |
| 4. Tune, train and test the SVM | `python -m svm.svm` | `svm/outputs/svm_results.json` |
| 5. Temporal shuffling experiment | `python -m lstm.temporal_shuffling` | `lstm/outputs/temporal_shuffling/` |
| 6. Compare the three models | `python comparison/result_comparison.py` | `comparison/outputs/` |

Notes:

- Step 2 trains the configurations listed in the script and writes them to a new `runN` folder each time. Step 3 tests the run named by `RUN_NAME` in `lstm/lstm_test.py`, currently `run2`.
- Step 5 refuses to overwrite an existing output folder. Delete or rename it before running again.
- The trained models and all results reported here are already in `lstm/outputs/`, `svm/outputs/` and `comparison/outputs/`, so steps 2–5 are needed only to reproduce them.

## Ethical Considerations

- **Acted labels.** CREMA-D contains actors portraying emotions on request. The labels describe the intended portrayal, not anyone's actual feelings, and acted emotion can be more stereotyped than natural speech. Performance here says little about recognizing real, spontaneous emotion.
- **Representativeness.** How people express emotion depends on individual habits, culture and language. The dataset has 91 actors, but the fixed split trains on 63 actors and uses 14 validation and 14 test actors. A model trained on these actors may learn their particular style and work worse, or unfairly, for other groups.
- **Privacy and misuse.** Inferring emotions from voice without informed consent intrudes on privacy and can lead to unfair treatment. The EU AI Act (Article 5(1)(f)) generally prohibits AI systems that infer emotions in workplaces and educational institutions, except for medical or safety reasons. This model is for academic research and comparison only, and its predictions should not be used to monitor, evaluate or make decisions about people.

## Limitations

- **Feature ablation not done.** The planned feature group ablation (removing groups of eGeMAPS features to measure their contribution) was not completed.

## Authors

| Member | Contribution |
|---|---|
| Peiqi (Harris) Zuo | LSTM experiments, hyperparameter tuning, validation performance analysis, and model configuration comparison |
| Mingxuan Wu | Shared evaluation pipeline and metrics; SVM baseline implementation and hyperparameter tuning; temporal shuffling experiment; model comparison and result visualization |
| Yiyun He | Data preprocessing and acoustic feature extraction; LSTM model implementation; LSTM training and debugging; LSTM hyperparameter tuning |

All three members wrote the final report together.

## References

- H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma. CREMA-D: Crowd-sourced emotional multimodal actors dataset. *IEEE Transactions on Affective Computing*, 5(4):377–390, 2014.
- European Parliament and Council of the European Union. Regulation (EU) 2024/1689 (Artificial Intelligence Act), Article 5(1)(f). *Official Journal of the European Union*, 2024.
- F. Eyben et al. The Geneva minimalistic acoustic parameter set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2):190–202, 2016.
- P. Kumari et al. Hybrid CNN-embedding fusion with MFCC-SVM for speech emotion recognition: Random vs actor-wise evaluation on CREMA-D. *PLOS One*, 21(8):e0355238, 2026.
