# Earthquake Monitor: user guide

Web tool to test the trained model on seismic recordings from anywhere: you give it a recording file, it finds the
earthquakes and picks their P and S arrival times. It is meant for the university (the supervisor and the laboratories).
**It is an experimental tool, not an official earthquake service:** for official information, refer to KOERI, AFAD or the
Geological Survey Department of Cyprus.

Model: **Model 3 v3 regional** (CNN + BiLSTM with P and S picking), trained on STEAD, then fine-tuned on
the Mediterranean earthquakes of STEAD (notebook 09, 2026-10-17), and tested on the KOERI stations of northern
Cyprus (LFK, EREN, LEF, MAGT, HSY). Only this model is loaded and used (`MODEL_FILE` in `app/inference.py`;
Model 3 v3 stays in `models/` to go back if needed).

## Start the tool

From the project folder (`projets/stage-sismique`):

```
python app/app.py
```

Wait for `Ready: open http://127.0.0.1:5000` (a few seconds), open http://127.0.0.1:5000 in a browser.
Stop with Ctrl+C.

Requirements: Python 3.11 with torch, obspy, flask, plotly, pandas, scipy, matplotlib, and the model file
`models/cnn_bilstm_phase_regional.pt`. No Internet access is needed: the tool only reads the file you give it.

## Use: a STEAD or INSTANCE name, or a recording file

Fill in one of the two and click **Analyse**. The recording must have **three components** (East, North, vertical;
unoriented horizontals 1 and 2 are used as N and E) and last **at least 60 s**. The page uses the full width of the
browser window (Ram, 2026-10-27).

**The name of a STEAD recording** (added 2026-10-27, Ram's request: pasting 6,000 rows is too heavy): paste a
trace_name copied from test.csv, merge.csv, Excel or HDFView (e.g. `BBGB.NC_20150413154804_EV`) in the name field.
The tool reads the signal and its attributes from `data/STEAD/merge.hdf5` on this PC and shows the
**true label** (category, P and S times) and the recording's **role in the project**: TEST or UNSEEN (a fair test),
TRAIN (the model learnt from it, not a fair test), VALIDATION (used to stop the training), or EXCLUDED (defective,
removed by the cleaning). Roles come from `data/splits/split_v3.csv` and `data/classification/excluded.csv`, read once.
Checked: BBGB.NC_20150413154804_EV (TEST): 1.0000, P 0.01 s and S 0.04 s after the labels; 113A.AE_20180115045154_NO
(TEST): 0.0003; 109C.TA_201603041044_NO (TRAIN): 0.0007; 109C.TA_201510210555_NO (EXCLUDED, identical components):
0.0000; an unknown name gives a clear message.

**The name of an INSTANCE recording: data from elsewhere** (added 2026-10-27, Ram: after the test set, test the
model with data from elsewhere). INSTANCE is the Italian seismic dataset for machine learning (INGV, CC BY 4.0); its
sample (10,000 recordings of 300 events, 1,000 noise recordings) is in `data/INSTANCE/sample_v3/`, see
`data/INSTANCE/README.md`. Copy a name from `data/INSTANCE/instance_list.csv` (opens in Excel), e.g.
`11030611.IV.OFFI..HH`, into the same name field. The tool reads the 120 s recording (61 windows) and shows the true
label (earthquake, quarry blast or noise; P and S of the INGV analysts) and whether it is a **fair test**: 27
recordings are also in STEAD (same station and time, or same earthquake at other stations) and the model learnt them,
so the page says "NOT a fair test" for them. **Accelerometers** (channels HN, 35% of INSTANCE) are flagged: in STEAD
the model saw accelerometers record noise only, never an earthquake, so a missed earthquake there can come from that.
A **quarry blast** is an explosion: the model was never taught to tell it from an earthquake.
Checked (inference only): 11030611.IV.T1246..HH earthquake 1.0000, P +0.04 s, S +0.04 s; 11030611.IV.OFFI..HH
1.0000, P +0.03 s; 11228201.IV.NRCA..HN (accelerometer, M3.4 at 7 km) 1.0000, P +0.03 s, S +0.11 s;
20070528T142806.IV.BOB..HH noise 0.0006; 20131205T210857.IV.ORZI..HN (accelerometer noise) 0.0047;
1112961.IV.APPI..EH quarry blast 0.9929; 1115611.MN.BNI..HH flagged "NOT a fair test" (in STEAD TRAIN).

**Pasted signal: removed** the same day (Ram: too heavy, the name is enough). It took three columns E, N, Z copied
from HDFView, Excel or a CSV; the code is in `archive/paste_removed_2026-10-27/`. A CSV file without a start time
still shows P and S in seconds from its start.

Accepted file formats:

- **MiniSEED, SAC, GSE2** or any other format ObsPy reads (format detected automatically). This is how data
  centres, datasets and laboratories usually deliver seismograms. When the file holds several stations or instruments (data packages, e.g. the Cyprus Geological Survey's), the
  best one is analysed: seismic channels only (state-of-health channels such as voltage or GPS are ignored), a
  seismometer before an accelerometer, then the highest sampling rate (100 Hz), then the station code; when it holds
  several separate recordings, the first one. A note on the page says which one was analysed and lists the others;
  `python -m src.split_package <file>` writes one file per earthquake, station and instrument. (Fixed 2026-10-28:
  before, the first network and band in alphabetical order was taken, which mixed stations and could pick
  state-of-health channels or a 20 Hz instrument.)
- **CSV**: one row per sample, columns `E`, `N`, `Z` (any case). The sampling rate comes from a `time_s` column,
  else from a line `# sampling_rate: 100`, else 100 Hz is assumed. Optional lines `# key: value` at the top
  give the start time (`# trace_start_time:`), the station (`# network_code:`, `# receiver_code:`) and the
  **true label** (`# trace_category:`, `# p_arrival_sample:`, `# s_arrival_sample:`). The files written by
  `python -m src.export_trace <trace_name>` have exactly this format.

Files up to 200 MB. A 60 s file takes a few seconds; one hour of 100 Hz recording about a minute.

**History:** until 2026-10-27 the tool downloaded the recording itself from the public data centres (a place or a
station code, and the date time of an earthquake). Ram's decision, 2026-10-27: the interface must let us test the
model with data from elsewhere, given as files, not search stations. The station-search version is archived in
`archive/station_search_removed_2026-10-27/` (and the earlier multi-station version in
`archive/multi_station_removed_2026-10-27/`). The regional S correction and the S check of that version needed the
station's and the earthquake's coordinates, so they went with it: the S shown is the model's own.

### What you get

- **Label in the file** (when the CSV carries it): the true category and the true P and S times, to compare with
  the model's answer below it.
- **Verdict** of the recording: the highest earthquake probability over the recording, the number of earthquakes
  detected and the remark ("High / Low probability of earthquake occurrence", threshold 0.5).
- **Earthquakes found:**

| Column | Meaning |
|---|---|
| P arrival (UTC) | Time the P wave reached the station, picked by the model |
| S arrival | Time of the S wave, or "not determined" when the windows do not agree on it |
| S - P | Delay between S and P. It grows with distance |
| Distance (approx.) | Rough distance to the earthquake: 8 km per second of S - P. Median error about 10 km on the Cyprus tests |
| Probability | Highest earthquake probability among the windows containing the P arrival |
| Windows agreeing on P | The 60 s window slides every second, so one arrival is seen by many windows. Fewer than about 15 means a weaker, less certain detection, except for a recording of exactly 60 s (any STEAD recording): it is a single window, so 1 is the maximum |
| Remark | "High probability of earthquake occurrence" at or above 0.5 |

- **Uncertain signals** (shown separately): periods where the probability went above 0.5 but no P arrival
  was timed by the windows. Either an earthquake too distant or too large for the model to time its waves
  (it was trained mostly on earthquakes within 300 km), or noise. Check them on the chart.
- **Warning for data sampled below 100 Hz** (for example 20 or 40 Hz BH channels): the data are resampled, but the
  frequencies above half the original rate are missing, so results are less reliable.
- **Download the list (CSV)** for Excel or further processing.
- **Interactive chart:** the signal (vertical component, band-pass 1-45 Hz) with the detected P (red) and S
  (blue), and below it the earthquake probability over time. Drag to zoom, double-click to reset (the mouse wheel
  no longer zooms, since 2026-10-27: scrolling the page over a chart zoomed it by accident). A recording of
  exactly 60 s (every STEAD recording) is a single window, so there is no curve of windows: its earthquake
  probability is drawn as a pale bar over the whole recording, with its value written, and the model's **P and S
  probability at every instant** (its phase outputs, `src/phase.py`) are drawn as a red and a blue curve. They stay
  at 0, rise at the P (or S) wave and fall back; their peaks are the P and S times (Ram's request, 2026-10-27: the
  graph must show the start, the rise and the fall). Checked: PNT.NN_20130807085131_EV (TEST, M1.0 at 48 km): P peak
  0.96 and S peak 0.89 on the analyst's times; 113A.AE_20180115045154_NO (TEST noise): both curves flat at 0.
- **Recordings longer than 60 s (since 2026-10-27, Ram):** a middle panel shows the same red (P) and blue (S)
  curves over the whole recording, exactly under the signal: for every instant, the average of the P and S
  probabilities of the 60 s windows that contain it (`mean_curves` of `Detector.score` in `src/monitor.py`, computed
  in the same pass, no extra model run). The average was chosen over the maximum: one clean peak per wave instead of
  stray bumps from single windows (OFFI: P peak 0.71 at 17.38 s, analyst 17.35 s; T1246: S peak 0.86 at 25.66 s,
  analyst 25.67 s; noise flat). A weak earthquake seen by few windows gives only a small bump. The bottom panel stays
  the earthquake probability of each window at its END time: it starts 60 s into the recording, and it falls about
  5 s after the P has left the window, while the S and the strongest shaking are still inside (the model learnt from
  STEAD that an earthquake window is noise followed by a P onset). Checked: OFFI (2 min), CQ.AKMS (4 min), one hour of
  KO.HSY (`data/real/continuous/event_03.mseed`, 88 s); same events and times as before the change.
- **Static image** of the same.

Checked on 2026-10-27: STEAD earthquake 109C.TA_20060723155859_EV exported to CSV: probability 1.0000, P 0.06 s and
S 0.09 s after the labels in the file; STEAD noise 109C.TA_201510210555_NO (a defective recording, three identical components, excluded from the split):
0.0000, no earthquake; STEAD test noise 113A.AE_20180115045154_NO: 0.0003; MiniSEED of CQ.AKMS
for the M2.3 of 2024-01-03 21:09:38.96 (4 min, 184 windows): probability 1.0000, P 0.05 s after the GSD analyst's P,
S 2.0 s before the analyst's S. Wrong files (no E, N, Z columns, unknown format, shorter than 60 s) give a clear message;
a list of recordings such as data/classification/test.csv is recognised and the message says how to export one of them.
Pasted, while that option existed (2026-10-27): the same STEAD earthquake copied as HDFView does (tabs, no header) gives P at 7.06 s and S at 19.03 s
from the start (labels 7.00 s and 18.94 s); with an Excel header row, the same; the whole CSV text, the label and the real
times; 4 min of CQ.AKMS pasted, P at 68.05 s (analyst 68.00 s); a 1.6 MB paste (5 min) works.

**Station saturated (clipped):** close to a strong earthquake the digitiser can reach its limit and the signal stays
stuck at one value (square plateaus). The app detects it (`src/clipping.py`: at least 10 identical consecutive samples
and 0.1 s, at more than half the component's peak; integer recordings below 1,000 counts skipped) and shows a warning
under the verdict, and "clipped: S unreliable" under the S of each arrival next to a clipped part. The P usually
arrives before the saturation and stays reliable. Checked: CQ.NATA, 15 km from the M5.3 of 2025-11-12, clipped 13.2 s
on Z and E (flagged); 0 flags on the 1,611 recordings of the analyst evaluation.

**One S per earthquake (engine fix, 2026-10-22):** when two arrivals got the same S wave, it is now kept only for the one
whose P is the latest before it; the other shows "not determined". Found in the M5.3 sequence of 2025-11-12, where an
aftershock received the S of the next one (S - P 21-23 s instead of about 4-6 s).

The former "Save your checks for training" menus and button were removed on 2026-10-22 (code archived in
`archive/lab_checks_removed_2026-10-22/`). The 5 checks saved with it remain in `data/lab_picks/`.

## Live monitor: removed (2026-10-27)

A live page (`/live`: KO stations of northern Cyprus and GE.CSS watched every 30 s, confirmation by 3 stations and
location) was built and tested on 2026-10-27, then removed the same day at Ram's request. Code, page, documentation
and data are in `archive/live_removed_2026-10-27/` (see its NOTE.md). The location test (`src/locate.py`,
`results/metrics/real/location/`) stays: it is an evaluation, not part of the interface.

## How it works

1. The 60 s window slides over the recording, one window every second. Each window is filtered (1-45 Hz),
   scaled and given to the model.
2. The model returns the probability that the window contains an earthquake, and for every sample the
   probability of a P arrival and of an S arrival.
3. Each window above 0.5 "votes" for the times of its P and S peaks (peaks above 0.15). Votes closer than
   0.5 s are grouped; a group supported by at least 3 windows (and 30% of the windows that contain it) is an
   event, timed by the median vote. S is searched up to 45 s after P (about 360 km); beyond 30 s only if no
   other P was detected in between (otherwise the wave belongs to the next earthquake). Code: `src/monitor.py`.
   A file of exactly 60 s gives one window, so one vote is enough there.
4. **Laboratory setting (2026-10-17):** one window every second and peaks from 0.15 (instead of every 5 s and
   0.3). Checked on 29 real KOERI hours: S timed for 17 of 18 main earthquakes (14 before), no extra false
   alarm in the quiet hours, 12 more detections inside aftershock sequences (probably small aftershocks missing
   from the EMSC catalogue). Settings `STEP_S`, `PICK_THRESHOLD` in `app/inference.py`.

## Tested performance (details in the internship report and the Notion work log)

| Test | Result |
|---|---|
| STEAD test set (42,804 traces) | detection F1 0.997 (19 earthquakes missed, 98 false alarms); P picks within 0.5 s: F1 0.982, mean error 0.04 s; S: F1 0.961, 0.07 s |
| STEAD Mediterranean test (2,625 traces of 1,239 earthquakes never seen) | P F1 0.913, S F1 0.790 (v3 before fine-tuning: 0.904, 0.780); beyond 150 km P +3 points, S +4 to +5 points |
| Real 60 s windows (KOERI) | recall 0.847 (P early) and 0.803 (P late), 1 false alarm in 970 noise windows (v3: 0.820, 0.760) |
| **Analyst picks, Cyprus region** (1,606 station arrivals of 114 earthquakes 2024-2026, 29 stations, manual picks of GSD and KOERI via EMSC) | P found 91%; Cyprus CQ stations: P found 98%, P within 0.5 s of the analyst 87%, median error 0.07 s; within 50 km: P within 0.5 s 90%, S within 1 s 79%; beyond 150 km P within 0.5 s about 50%. S within 1 s 66% overall |
| Continuous KOERI recordings (laboratory setting) | 18 of 19 catalogued earthquakes found (one fell in a recording gap, one M3.7 missed), 0 detection in 7.8 ordinary hours |

## Known limits

- **No location, no magnitude:** the distance is a rough estimate from S - P. One recording is analysed at a
  time, so the earthquake is not located.
- **S is often missing for large or distant earthquakes** (M > 4.5, or beyond about 100 km), and often late by
  a fraction of a second to 2 s: the model times the S energy, analysts the onset.
- Weak signals are missed: recall 0.15 below 0 dB of signal-to-noise ratio.
- **Tested mostly in Cyprus.** Distant earthquakes, very large near ones and data below 100 Hz are weak points.
- Small earthquakes inside the coda of a previous one can be missed or merged.
- **Saturated stations** close to a strong earthquake (flagged by the app): S unreliable there; STEAD has almost no
  clipped recordings, so the model never learnt them.

## Next steps (roadmap)

1. **Test on another labelled dataset:** INSTANCE (Italy) can be given to the tool by name since 2026-10-27.
   Next: metrics and confusion matrix on its 11,000 recordings (inference only), velocity and accelerometers apart.
2. **Location:** tested offline on 114 Cyprus earthquakes (`src/locate.py`: median error 10.4 km with the
   model's picks); the live monitor that used it was removed (archive/live_removed_2026-10-27/).
3. **Magnitude** from the amplitudes, once the location is known.
4. Run it on a server of the university, with access restricted to the laboratories.
