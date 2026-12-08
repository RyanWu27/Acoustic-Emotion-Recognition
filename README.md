# Acoustic-Emotion-Recognition
Speech emotion recognition using frame-level acoustic features and LSTM networks without relying on linguistic content.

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

## References

- H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma. CREMA-D: Crowd-sourced emotional multimodal actors dataset. *IEEE Transactions on Affective Computing*, 5(4):377–390, 2014.
- F. Eyben et al. The Geneva minimalistic acoustic parameter set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2):190–202, 2016.
- P. Kumari et al. Hybrid CNN-embedding fusion with MFCC-SVM for speech emotion recognition: Random vs actor-wise evaluation on CREMA-D. *PLOS One*, 21(8):e0355238, 2026.
