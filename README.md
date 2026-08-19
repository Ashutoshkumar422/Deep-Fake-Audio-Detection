# 🎙️ Fake Audio Detection using Deep Learning

A deep learning-based **Fake Audio Detection System** that classifies an input audio file as either **REAL** or **FAKE**.

The system processes raw audio using **Librosa**, converts it into a **Mel-spectrogram representation**, and passes the extracted representation to a trained **TensorFlow/Keras binary classification model**.

The project also includes dataset balancing, batch-based audio preprocessing, individual audio prediction, classification metrics, and confusion matrix visualization.

---

## 📌 Project Overview

With the increasing use of AI-based voice generation and audio manipulation technologies, distinguishing between authentic and artificially generated audio has become an important problem.

This project provides an audio classification pipeline that:

1. Loads real and fake audio samples.
2. Balances the two classes.
3. Loads audio at a fixed sampling rate.
4. Converts audio into a fixed 2-second segment.
5. Pads shorter audio and truncates longer audio.
6. Generates Mel-spectrograms.
7. Converts the spectrogram into decibel scale.
8. Sends the spectrogram to a trained Keras model.
9. Produces a probability score.
10. Classifies the audio as **REAL** or **FAKE**.
11. Evaluates the model using a confusion matrix and classification report.

---

# 🚀 Key Features

* 🎧 Audio-based fake/real classification
* 🔊 Supports `.wav`, `.mp3`, `.mp4`, and `.m4a`
* ⚖️ Automatic class balancing
* ⏱️ Fixed 2-second audio processing
* 🎵 Mel-spectrogram feature extraction
* 🤖 TensorFlow/Keras trained model
* 📊 Probability-based prediction
* 📈 Classification report
* 🔲 Confusion matrix
* 🌊 Audio waveform visualization
* 🔄 Batch-based data loading using Keras `Sequence`

---

# 🏗️ System Architecture

The overall workflow of the project is:

```text
                    ┌─────────────────────┐
                    │     Input Audio     │
                    │   WAV / MP3 / M4A   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Audio Loading     │
                    │      Librosa        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Fixed Duration      │
                    │     2 Seconds       │
                    │ Pad / Truncate      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Mel-Spectrogram     │
                    │ Feature Extraction  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Power → dB Scale    │
                    │ 64 Mel Bands        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Trained Keras Model │
                    │ Binary Classifier   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Prediction Score    │
                    │      0 → FAKE       │
                    │      1 → REAL       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Final Classification│
                    │   REAL / FAKE       │
                    └─────────────────────┘
```

---

# 🔄 Complete Project Workflow

```mermaid
flowchart TD

    A[Real Audio Dataset] --> C[AudioDataGenerator]
    B[Fake Audio Dataset] --> C

    C --> D[Balance Classes]

    D --> E[Load Audio using Librosa]

    E --> F[Resample Audio to 16 kHz]

    F --> G[Convert to Fixed 2 Seconds]

    G --> H{Audio Length}

    H -->|Longer than 2 sec| I[Truncate Audio]
    H -->|Shorter than 2 sec| J[Zero Padding]

    I --> K[Mel-Spectrogram]
    J --> K

    K --> L[64 Mel Frequency Bands]

    L --> M[Power to Decibel Conversion]

    M --> N[Add Channel Dimension]

    N --> O[Trained Keras Model]

    O --> P[Prediction Probability]

    P --> Q{Probability > 0.5}

    Q -->|Yes| R[REAL]
    Q -->|No| S[FAKE]

    O --> T[Model Evaluation]

    T --> U[Confusion Matrix]
    T --> V[Classification Report]
```

---

# 🧠 How the System Works

## 1. Dataset

The notebook uses separate directories for real and fake audio.

### Training data

```text
real/
├── audio1.wav
├── audio2.wav
├── audio3.wav
└── ...

fake/
├── audio1.wav
├── audio2.wav
├── audio3.wav
└── ...
```

The project accepts:

```text
.wav
.mp3
.mp4
.m4a
```

---

# ⚖️ 2. Dataset Balancing

The project balances the number of real and fake samples.

For example:

```text
Real samples = 5000
Fake samples = 3000
```

The generator selects:

```text
3000 Real
3000 Fake
```

This prevents the model evaluation/training pipeline from being dominated by the larger class.

The implementation uses:

```python
min_count = min(len(real_files), len(fake_files))

real_files = random.sample(real_files, min_count)
fake_files = random.sample(fake_files, min_count)
```

The labels are:

```text
0 → FAKE
1 → REAL
```

---

# 🎧 3. Audio Preprocessing

Each audio file is loaded using Librosa:

```python
audio, _ = librosa.load(f, sr=16000)
```

The project therefore uses:

```text
Sampling Rate = 16,000 Hz
```

This provides a consistent representation for every audio file.

---

# ⏱️ 4. Fixed Audio Duration

The model expects audio with a fixed duration.

The project uses:

```text
Maximum Duration = 2 seconds
```

Therefore:

### If audio is longer than 2 seconds

It is truncated:

```python
audio = audio[:max_len]
```

### If audio is shorter than 2 seconds

Zero padding is applied:

```python
audio = np.pad(
    audio,
    (0, max_len - len(audio))
)
```

This ensures that every input has the same temporal length.

---

# 🎵 5. Mel-Spectrogram Extraction

Raw audio is converted into a Mel-spectrogram.

```python
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=16000,
    n_mels=64,
    n_fft=512,
    hop_length=160
)
```

The important parameters are:

| Parameter     |     Value |
| ------------- | --------: |
| Sampling rate | 16,000 Hz |
| Duration      | 2 seconds |
| Mel bands     |        64 |
| FFT size      |       512 |
| Hop length    |       160 |

The Mel-spectrogram represents how the frequency content of the audio changes over time.

---

# 📊 6. Conversion to Decibel Scale

The Mel-spectrogram is converted into a logarithmic decibel representation:

```python
mel_db = librosa.power_to_db(
    mel,
    ref=np.max
)
```

This makes the representation more suitable for a machine learning model because audio power can vary over a very large range.

---

# 🔲 7. Input Tensor Preparation

After generating the Mel-spectrogram, a channel dimension is added:

```python
mel_db = mel_db[..., np.newaxis]
```

The batch dimension is then added during individual prediction:

```python
mel_db = np.expand_dims(
    mel_db,
    axis=0
)
```

Conceptually, the input becomes:

```text
Batch
  ↓
Mel Frequency
  ↓
Time
  ↓
Channel
```

---

# 🤖 8. Trained Model

The notebook loads an already trained Keras model:

```python
model = load_model(
    "best_model7.keras"
)
```

The model produces a binary prediction probability.

The notebook itself does **not include the model architecture or training code**, so the exact neural network architecture should not be assumed from this notebook alone.

---

# 🎯 9. Prediction

For an input audio file:

```python
pred = model.predict(mel_db)[0][0]
```

The prediction is converted into a class using a threshold of `0.5`.

```python
if pred > 0.5:
    print("Prediction: FAKE")
else:
    print("Prediction: REAL")
```

Therefore the decision rule is:

```text
Prediction probability > 0.5
              │
              ├── Yes → FAKE
              │
              └── No  → REAL
```

> Note: The notebook's comments define labels as `1 = REAL` and `0 = FAKE`, while the individual prediction function interprets `pred > 0.5` as `FAKE`. This means the inference label mapping should be verified against the actual training configuration of `best_model7.keras` before deployment.

---

# 🔬 10. Model Evaluation

The project evaluates the model using a separate test generator.

The test predictions are generated using:

```python
y_pred_prob = model.predict(test_gen)
```

The probabilities are converted into binary classes:

```python
y_pred = (
    y_pred_prob > 0.5
).astype(int).flatten()
```

The true labels are collected from the test generator.

---

# 📈 11. Classification Report

The project generates:

```python
classification_report(
    y_true,
    y_pred,
    target_names=[
        "Fake (0)",
        "Real (1)"
    ]
)
```

The classification report provides common metrics such as:

### Precision

Out of all samples predicted as a particular class, how many were actually that class.

### Recall

Out of all actual samples belonging to a class, how many were correctly detected.

### F1-score

Harmonic mean of precision and recall.

### Support

Number of samples belonging to each class.

---

# 🔲 12. Confusion Matrix

The project also calculates:

```python
cm = confusion_matrix(
    y_true,
    y_pred
)
```

The confusion matrix helps identify:

```text
                Predicted
              Fake    Real

Actual Fake     TN      FP

Actual Real     FN      TP
```

It is useful for understanding whether the model is incorrectly identifying real audio as fake or fake audio as real.

---

# 🌊 13. Waveform Visualization

For individual audio prediction, the project plots the waveform:

```python
plt.plot(audio)
```

This provides a visual representation of the amplitude of the audio signal over time.

---

# 📂 Project Structure

A recommended GitHub structure for this project is:

```text
Fake-Audio-Detection/
│
├── README.md
│
├── notebook/
│   └── fake-audio-detector.ipynb
│
├── model/
│   └── best_model7.keras
│
├── data/
│   ├── real/
│   └── fake/
│
├── test_audio/
│   ├── real.mp3
│   └── fake.mp3
│
├── src/
│   ├── preprocessing.py
│   ├── prediction.py
│   └── evaluation.py
│
├── requirements.txt
│
└── .gitignore
```

---

# 🛠️ Technologies Used

| Technology       | Purpose                        |
| ---------------- | ------------------------------ |
| Python           | Main programming language      |
| TensorFlow       | Deep learning framework        |
| Keras            | Model loading and prediction   |
| Librosa          | Audio processing               |
| NumPy            | Numerical computation          |
| Scikit-learn     | Evaluation metrics             |
| Matplotlib       | Visualization                  |
| Seaborn          | Confusion matrix visualization |
| Jupyter Notebook | Experimentation                |

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Fake-Audio-Detection.git
```

Move into the project:

```bash
cd Fake-Audio-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 📋 Requirements

Example `requirements.txt`:

```text
numpy
librosa
tensorflow
scikit-learn
matplotlib
seaborn
jupyter
```

---

# ▶️ Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebook/fake-audio-detector.ipynb
```

Make sure the trained model is available at the expected location.

Then run the preprocessing and prediction cells.

---

# 🎤 Predict a New Audio File

The project provides a function:

```python
predict_audio("path/to/audio.mp3")
```

For example:

```python
predict_audio("test_audio/fake.mp3")
```

The system:

```text
Audio
 ↓
Librosa
 ↓
16 kHz
 ↓
2-second segment
 ↓
Mel-spectrogram
 ↓
Decibel conversion
 ↓
Keras Model
 ↓
Probability
 ↓
REAL / FAKE
```

---

# 🔍 Example Prediction

Example output:

```text
Prediction: FAKE (0.8734)
```

or:

```text
Prediction: REAL (0.2315)
```

The numerical value represents the model output used by the notebook's threshold-based decision function.

---

# 📊 Evaluation Pipeline

```text
Test Dataset
      │
      ▼
AudioDataGenerator
      │
      ▼
Mel-Spectrograms
      │
      ▼
Trained Model
      │
      ▼
Prediction Probabilities
      │
      ▼
Threshold = 0.5
      │
      ▼
Predicted Labels
      │
      ├───────────────┐
      ▼               ▼
Confusion Matrix   Classification
                    Report
```

---

# 💡 Why Mel-Spectrogram?

Raw audio is a one-dimensional time-domain signal.

A Mel-spectrogram transforms the audio into a time-frequency representation.

This allows the model to learn patterns related to:

* Frequency distribution
* Temporal changes
* Harmonic structure
* Spectral characteristics
* Differences between authentic and generated/manipulated speech

This representation is particularly useful for deep learning-based audio classification.

---

# 🎯 Applications

Potential applications include:

* Deepfake voice detection
* Synthetic speech detection
* Voice authentication
* Media verification
* Digital forensics
* Content authenticity analysis
* Fraud prevention
* Audio security systems

---

# ⚠️ Important Limitations

This project should not be treated as a perfect deepfake detector.

Performance can vary depending on:

* Audio quality
* Compression
* Background noise
* Recording devices
* Unseen voice generators
* Different languages
* Different codecs
* Dataset distribution

The notebook also uses a **fixed 2-second audio segment**, so longer recordings are truncated rather than analyzed completely.

---

# 🚀 Future Improvements

Possible improvements include:

### 1. Analyze Complete Audio

Instead of using only the first 2 seconds, split long audio into multiple overlapping segments and aggregate their predictions.

### 2. Data Augmentation

Introduce:

* Background noise
* Pitch variation
* Time stretching
* Speed variation
* Volume changes

### 3. Better Feature Representations

Experiment with:

* MFCC
* Log-Mel spectrogram
* Chroma features
* Spectral contrast
* Raw waveform representations

### 4. Stronger Models

Future versions could compare architectures such as:

* CNN
* CRNN
* LSTM
* Transformer-based audio models
* Pre-trained speech/audio encoders

### 5. Deployment

The model can be deployed using:

```text
FastAPI
      ↓
REST API
      ↓
Audio Upload
      ↓
Preprocessing
      ↓
Model Prediction
      ↓
JSON Response
```

---

# 🔐 Ethical Considerations

Audio deepfake detection can support digital safety and media authenticity. However, model predictions should be treated as evidence rather than absolute proof.

False positives and false negatives are possible, especially when the model encounters audio generated using techniques that were not represented in the training data.

---

# 📚 Project Workflow Summary

```text
                 FAKE AUDIO DETECTION
                         │
                         ▼
                Collect Audio Data
                         │
                         ▼
               Real / Fake Classes
                         │
                         ▼
                Balance the Dataset
                         │
                         ▼
                 Load Audio Files
                         │
                         ▼
                 Resample → 16 kHz
                         │
                         ▼
               Fixed Duration → 2 sec
                         │
                  ┌──────┴──────┐
                  │             │
              Too Long       Too Short
                  │             │
               Truncate        Pad
                  │             │
                  └──────┬──────┘
                         ▼
                 Mel-Spectrogram
                         │
                         ▼
                  Power → dB
                         │
                         ▼
                 Trained Keras Model
                         │
                         ▼
                  Prediction Score
                         │
                         ▼
                    REAL / FAKE
                         │
                         ▼
             Model Evaluation
               /             \
              ▼               ▼
       Classification      Confusion
          Report            Matrix
```

---

# 👨‍💻 Author

**Ashutosh Kumar**

M.Tech – Computer Science & Engineering (Analytics)

National Institute of Technology, Delhi

---

# ⭐ Conclusion

This project demonstrates an end-to-end pipeline for **audio authenticity classification** using deep learning.

The core idea is to transform an audio waveform into a **Mel-spectrogram**, which provides a compact time-frequency representation, and then use a trained Keras classifier to distinguish between real and fake audio.

The project combines:

```text
Audio Processing
       +
Feature Extraction
       +
Deep Learning
       +
Binary Classification
       +
Model Evaluation
```

making it a practical foundation for research and development in **AI-generated audio and deepfake detection**.
