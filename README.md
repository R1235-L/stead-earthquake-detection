# Earthquake Detection and P/S Phase Picking with Deep Learning (STEAD)

Internship project, Department of Artificial Intelligence Engineering, Near East University (Nicosia), 2026.
Author: Ramazane Mpoyi Lukusa.

Given a 60-second, three-component seismic recording, the selected model gives:

- the **probability that it contains an earthquake**, with a remark ("High / Low probability of earthquake
  occurrence", threshold 0.5);
- the **arrival times of the P and S waves**.

The model **detects** earthquakes that are already in a recording; it does not predict future earthquakes.
A Flask web tool (`app/`) runs it on any recording file.

## The web tool

Give it a recording (a STEAD or INSTANCE name, or a MiniSEED, SAC or CSV file of at least 60 s on three
components). A 60-second window slides every second over the recording and the model answers for each.

![Input page of the web tool](docs/images/app_input.png)

*Input page: the name of a recording, or a file.*

![Result for a real earthquake recorded in Cyprus](docs/images/app_result_earthquake.png)

*A real M4.2 earthquake recorded by station AKMS of the Cyprus Geological Survey (15 March 2023), never used in
training: probability 1.0000, the remark, and the P and S arrival times picked by the model, next to the analyst
times given in the file.*

![Signal and model response](docs/images/app_chart_earthquake.png)

*The same recording: the signal (vertical component) above, the model's response below, with the P (red) and
S (blue) probability curves and the picked arrivals.*

![Result for a noise window](docs/images/app_result_noise.png)

*A noise window from the same station: probability 0.0001, "Low probability of earthquake occurrence".*

## How it works

![From the data to the web tool](docs/images/pipeline.png)

*The work, from the raw data to the web tool.*

![Model input](docs/images/input_example.png)

*The input: 60 s on three components (E, N, Z) at 100 Hz. Left, an earthquake (label 1) with its analyst P and S
arrivals; right, noise (label 0).*

![Architecture of the selected model](docs/images/architecture.png)

*The selected model (`src/phase.py`): a convolutional encoder reduces the 6,000 samples to 93 steps, a bidirectional
LSTM with attention gives the earthquake probability, and a decoder with skip connections (as in PhaseNet) gives,
at every sample, the probability of a P arrival, an S arrival or nothing.*

## Results

Three models were trained on the same split of STEAD (Mousavi et al., 2019): a Random Forest on 45 hand-made
features, a 1D CNN, and a CNN-BiLSTM with a phase decoder (selected).

| | Random Forest | 1D CNN | CNN-BiLSTM (selected) |
|---|---|---|---|
| STEAD test set (42,804 recordings): missed earthquakes / false alarms | 309 / 286 | 28 / 22 | 19 / 98 |
| 4,000 noise recordings with the same 3 s taper on both edges: false alarms (before -> after) | 64 -> 201 | 3 -> 345 | 12 -> 27 |
| Real KOERI stations, Cyprus and Turkey (937 earthquakes, 970 noise windows): earthquakes found | 67.4% (6 false alarms) | 67.3% (1) | **84.7% (1)** |

The 1D CNN looks best on STEAD, but it partly learned that tapered edges mean "earthquake", a regularity of STEAD
that real stations do not have; the selected model tapers every recording itself and finds the most earthquakes on
real stations. On the STEAD test set it picks the P wave with an F1 of 0.982 (mean absolute error 0.041 s) and the
S wave with an F1 of 0.961 (0.073 s). Known limit: far from the source (50-150 km), about 15% of S picks are off by
2 s or more.

![Errors on the STEAD test set](docs/images/choice_stead.png)

![False alarms when only the edges change](docs/images/choice_edges.png)

![Earthquakes found on real stations](docs/images/choice_real.png)

*Why the CNN-BiLSTM was selected: on STEAD the 1D CNN makes fewer errors (top), but it relies on the tapered
edges of STEAD recordings (middle), and on real stations the CNN-BiLSTM finds the most earthquakes (bottom).*

## Repository structure

| Folder | Content |
|---|---|
| `src/` | All the code: data reading and preparation (`data.py`, `config.py`), features (`features.py`), models (`deep.py`, `phase.py`), evaluation scripts |
| `notebooks/` | Kaggle training notebooks, numbered in working order; `08` trains the selected model and `09` fine-tunes it on Mediterranean STEAD earthquakes. `_build/` holds the scripts that generate them |
| `app/` | Web tool (Flask): give it a recording, it returns the probability, the remark and the P and S times (see `app/README.md`) |
| `models/` | Trained PyTorch weights; the web tool uses `cnn_bilstm_phase_regional.pt` |
| `results/` | Figures and metrics (CSV, JSON) of every model and test |
| `docs/` | Dataset overview and input/output workbooks, note on the S-wave limits, README images (`docs/images/`) |
| `kaggle/` | Script that packs the code for a Kaggle upload |

Where the inputs enter the models and the outputs come out: `src/data.py` (`read_waveform`, `preprocess`),
`src/phase.py` (`CNNBiLSTMPhase`, `PhaseDataset`, `run_epoch`: the model call is `det, ph = model(x)`, and
`predict`), `app/inference.py` (`Model.predict`).

## Data (not included)

- **STEAD** (CC BY 4.0): about 98 GB, downloaded from Kaggle (`isevilla/stanford-earthquake-dataset-stead`);
  expected in `data/STEAD/` as `merge.csv` and `merge.hdf5` (see `data/README.md`). Paths are set in `src/config.py`.
- **Real-station recordings** used for testing come from public FDSN networks (KOERI, network KO; Geological Survey
  Department of Cyprus, network CQ) and are not redistributed here.

## Run

```
pip install -r requirements.txt
python app/app.py          # then open http://127.0.0.1:5000
```

The web tool needs only the model file in `models/`. Training notebooks are meant to be run on Kaggle with a GPU,
cell by cell.

## References

- Mousavi, S. M., Sheng, Y., Zhu, W., & Beroza, G. C. (2019). STanford EArthquake Dataset (STEAD): A global data
  set of seismic signals for AI. *IEEE Access, 7*, 179464-179476. https://doi.org/10.1109/ACCESS.2019.2947848
- Zhu, W., & Beroza, G. C. (2019). PhaseNet: A deep-neural-network-based seismic arrival-time picking method.
  *Geophysical Journal International, 216*(1), 261-273. https://doi.org/10.1093/gji/ggy423
- Mousavi, S. M., Zhu, W., Sheng, Y., & Beroza, G. C. (2019). CRED: A deep residual network of convolutional and
  recurrent units for earthquake signal detection. *Scientific Reports, 9*, 10267.
  https://doi.org/10.1038/s41598-019-45748-1

## License

Code: MIT (see `LICENSE`). STEAD is distributed under CC BY 4.0 by its authors; it is not part of this repository.
