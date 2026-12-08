# Predictive Maintenance: Bearing Fault Detection from Vibration Data

A small machine-learning project that detects faulty rolling-element bearings from vibration signals. It was my first machine-learning project, built while learning Python, with the help of AI tools.

![Results](figures/results.png)

## The idea

A damaged bearing vibrates differently from a healthy one: the vibration is stronger and contains sharp impacts each time a rolling element passes over the defect. If we describe each short piece of signal with a few numbers, a simple classifier can learn to tell healthy from faulty bearings.

```
.mat recordings (vibration, 12,000 samples/s for the fault files)
        |
Split into 0.1 s windows (1,200 samples each)
        |
3 features per window: RMS, Peak, Kurtosis
        |
StandardScaler (puts the 3 features on the same scale)
        |
Logistic Regression -> 0 = healthy, 1 = faulty
```

| Feature  | What it measures                                   | Why it helps                               |
|----------|----------------------------------------------------|--------------------------------------------|
| RMS      | Overall energy of the vibration                    | Faulty bearings vibrate more strongly      |
| Peak     | Largest absolute value in the window               | Defects create large spikes                |
| Kurtosis | How "spiky" the signal is compared to a normal one | Repeated impacts give high kurtosis        |

## Evaluation

Windows from the same recording are very similar, so a random train/test split would give an over-optimistic result. Instead, **two complete recordings are held out for testing** (`Normal_1` and `IR014_1`) and the model never sees any window from them during training.

Result on the held-out recordings: **504/504 windows classified correctly**.

**Limitations.** The test set contains only two recordings, so this result does not show that the model generalises to other machines, loads or fault types. The model only separates healthy from faulty; it does not identify the type or size of the fault. Finally, in the CWRU dataset the healthy recordings are sampled at 48 kHz while the fault recordings are sampled at 12 kHz; the scripts use 12 kHz for every file, so a healthy window covers 0.025 s instead of 0.1 s. Resampling all recordings to the same rate is the next improvement.

## Data

The data comes from the [Case Western Reserve University (CWRU) Bearing Data Center](https://engineering.case.edu/bearingdatacenter). It is not included in this repository.

1. Download the 12 kHz drive-end files used here from the CWRU website.
2. Put them in a folder named `data/` and rename them as below (the scripts read the drive-end signal, `*_DE_time`).

| File name in `data/` | Condition                                   |
|----------------------|---------------------------------------------|
| `normal_0.mat`       | Healthy, 0 hp load                          |
| `Normal_1.mat`       | Healthy, 1 hp load (**test**)               |
| `IR007_0.mat`        | Inner-race fault 0.007", 0 hp               |
| `IR014_1.mat`        | Inner-race fault 0.014", 1 hp (**test**)    |
| `B007_0.mat`         | Ball fault 0.007", 0 hp                     |
| `0R007@6_0.mat`      | Outer-race fault 0.007" at 6:00, 0 hp       |

## How to run

```bash
pip install -r requirements.txt
python 01_explore_data.py   # first exploration: signals and FFT around the bearing fault frequencies
python process_data.py      # features, training and evaluation on held-out recordings
python make_figures.py      # saves figures/results.png
```

## Files

- `features.py`: computes RMS, peak and kurtosis for one window
- `01_explore_data.py`: first exploration of the signals, including the FFT around the bearing fault frequencies (BPFI, BPFO, BSF)
- `process_data.py`: builds the dataset, trains the classifier and evaluates it on held-out recordings
- `make_figures.py`: creates the results figure

## Tools

Python, NumPy, SciPy, pandas, Matplotlib, scikit-learn
