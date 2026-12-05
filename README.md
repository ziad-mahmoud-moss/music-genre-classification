# Music Genre Classification

Audio classification experiments on GTZAN, with an interactive Streamlit app for predicting the genre of uploaded WAV recordings.

Built by **Ziad Mahmoud** as part of the **Elevvo Machine Learning Internship**.

## What the project includes

- A comparison of tabular SVM, a custom CNN, and frozen ImageNet ResNet18 features with logistic regression on spectrogram images.
- A separate raw-audio inference pipeline with 74 features extracted using Librosa.
- A Streamlit interface with audio playback, genre predictions, probability estimates, waveform and mel-spectrogram plots, feature inspection, and CSV export.
- Saved split assignments, predictions, classification reports, confusion matrices, and training curves.

Supported genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, and rock.

## Recorded results

The original experiment contains **999 usable tracks**: 699 training, 150 validation, and 150 test tracks. One track was excluded. The split assignments are saved in `outputs/data_splits.csv`.

| Experiment | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Tabular SVM, supplied dataset features | 71.33% | 0.7121 |
| Custom CNN, supplied spectrogram images | 40.67% | 0.3996 |
| Frozen ResNet18 + logistic regression | 60.67% | 0.5993 |
| Audio SVM extension, 74 extracted features | 74.00% | 0.7319 |

The tabular SVM was selected in the original comparison using validation macro F1. The deployed app uses the separate **Audio SVM extension**.

**Evaluation limits:** the audio extension was developed after inspecting the original test results and reuses the same test split. Its score is not a fresh independent evaluation. Splitting by filename does not guarantee separation by artist or recording. These results describe this GTZAN experiment; performance on other recordings may differ.

![Original model comparison](outputs/approach_test_comparison.png)

![Audio SVM confusion matrix](outputs/audio_svm_confusion_matrix.png)

## Run the app

Use **Python 3.11**. From a terminal in the project folder:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit, upload a WAV recording, optionally play it, and select **Analyze music**.

The app requires the committed `models/audio_svm.joblib`, `audio_features.py`, and the evaluation files under `outputs/`. The original GTZAN audio and images are not required to classify a new uploaded WAV file.

### Audio processing

- Mono audio resampled to **22,050 Hz**.
- At least **3 seconds** of audio; up to the first **30 seconds** are analyzed.
- **74 features**: 40 MFCC statistics, 24 chroma statistics, and 10 other audio statistics.
- Imputation, feature scaling, and an RBF SVM are saved in the model pipeline.
- Displayed probabilities are model estimates, not guarantees.

The app checks the feature-extractor hash and Librosa version against the saved training configuration. Keep `audio_features.py` paired with the model. After changing the extractor, rerun the audio training notebook and save the updated model before running inference.

## Reproduce the notebooks

Install the additional notebook dependencies:

```bash
python -m pip install -r requirements-notebooks.txt
```

Download the GTZAN Kaggle distribution containing the following items and place them under the project folder's `Data` directory:

| Path | Used by |
| --- | --- |
| `Data/features_30_sec.csv` | Original tabular comparison |
| `Data/images_original/` | CNN and ResNet18 experiments |
| `Data/genres_original/` | Audio validation and raw-audio feature extraction |

Then run these notebooks from the project root, in order:

1. `music_genre_classification.ipynb`: prepares the original experiments, saves the shared split and evaluation outputs, and trains the tabular and image approaches.
2. `audio_inference_training.ipynb`: reuses the saved split, extracts features directly from audio, selects the SVM configuration using validation data, and saves the inference model used by the app.

ResNet18 pretrained weights may need to download on the first run. Image-model training takes longer on a CPU. The source dataset is excluded from this repository; obtain it from its provider under the applicable terms.

## Repository guide

| File or directory | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and inference |
| `audio_features.py` | Shared raw-audio feature extractor |
| `music_genre_classification.ipynb` | Original tabular, CNN, and transfer-learning comparison |
| `audio_inference_training.ipynb` | Raw-audio feature extraction and Audio SVM training |
| `models/` | Saved trained models |
| `outputs/` | Split manifest, metrics, reports, plots, predictions, and feature cache |
| `requirements.txt` | App dependencies, with the model's critical versions pinned |
| `requirements-notebooks.txt` | Additional notebook and image-training dependencies |

The supplied CSV feature pipeline and the 74-feature audio pipeline are separate. Their feature columns are not interchangeable. The statement about absent upload inference in the original `outputs/experiment_summary.json` describes the original notebook; the later audio notebook and Streamlit app implement that extension.
