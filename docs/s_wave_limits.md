# S-wave picking on real Cyprus stations: what was tried, and the limit that remains

Summary for the internship report. Decision (Ram, 2026-10-30): no further retraining for the S wave; the app keeps
the regional model (`models/cnn_bilstm_phase_regional.pt`). Details and file paths: `docs/SESSION_HANDOFF.md`.

## The problem
On real Cyprus stations the app picks the P wave well, but its S time is sometimes wrong by 2 s or more, almost
always too late. The share of these large S errors grows between 50 and 150 km.

Regional model (app), Cyprus test earthquakes (743 recordings, analysts' P and S), app's engine:

| Distance | S within 1 s | S off by 2 s or more | S missing |
|---|---|---|---|
| < 50 km | 78.2% | 5.4% | 1.3% |
| 50-100 km | 62.8% | 14.7% | 3.5% |
| 100-150 km | 58.9% | 16.8% | 6.5% |
| >= 150 km | 70.7% | 3.4% | 8.6% |
| All | 68.0% | 11.0% | 3.6% |

P on the same set: 96.4% of arrivals found, 87.7% within 0.5 s, median error 0.09 s.

## How every attempt was measured
- Reference: the analysts' P and S (Cyprus Geological Survey, KOERI, ISC bulletin).
- Test sets never used for training or for choosing settings: raw recordings of October 2026 (with 60 quiet
  recordings for false alarms), the Geological Survey package, and the Cyprus test earthquakes.
- The app's own engine on whole recordings (60 s windows every 1 s, pick threshold 0.15), not isolated windows.
- Adoption criteria fixed before the first training run and never changed: large S errors at least halved; S within
  1 s +10 points or more; P, detection and false alarms not worse; STEAD tests without notable drop.

## What was tried

| Attempt | Date | Result | Decision |
|---|---|---|---|
| AIC onset picker on the horizontals around the model's S (`src/s_refine.py`) | 2026-10-28 | within 1 s 70.9% -> 71.1%, more large errors | rejected |
| S taken on the rising edge of the S curve (`Detector.s_edge`) | 2026-10-28 | held-out within 1 s 62.4% -> 65.5% (raw test alone 52.9% -> 47.1%); large errors unchanged | not enabled (Ram, 2026-10-30) |
| Other engine rules to choose among S candidates (`src/s_choice.py`) | 2026-10-29 | best rule 69.8% -> 70.8% within 1 s, large errors 10.3% -> 9.7% | none kept |
| Fine-tuning A: EMSC analyst picks 2024-2026, 1,195 training recordings | 2026-10-29 | Cyprus test (288 recordings then) large errors 8.5% -> 8.1% | not adopted |
| Fine-tuning B: + ISC bulletin 2018-2023, 3,181 recordings (537 at 100-150 km instead of 170) | 2026-10-30 | see below | not adopted |

Fine-tuning B, regional model -> model B, app's engine (1,020 recordings):

| Set | S off by 2 s or more | S within 1 s |
|---|---|---|
| Raw test Oct 2026 | 35.1% -> 31.6% | 48.6% -> 50.0% |
| Geological Survey package | 12.0% -> 12.8% | 63.9% -> 66.9% |
| Cyprus test earthquakes | 11.0% -> 9.2% | 68.0% -> 72.6% |

At 100-150 km, the band with three times more training data, S within 1 s rose from 58.9% to 67.0% and missing S
fell from 6.5% to 2.8%, but large errors stayed at 16.8% -> 16.5%. B also raised false alarms on the STEAD test
from 98 to 185 (notebook test).

## What the measurements show
1. **More data improves S precision, not the large errors.** These are two different problems.
2. **The large errors are the same recordings for every model.** 58 of the regional model's 79 large errors remain
   with model B.
3. **The model is wrong, not the label.** The analyst S lies 0.97 s (median) from the S expected from the distance;
   the engine's S lies 2.48 s from it. The engine is closer in only 22% of these cases. Label quality was checked
   independently of the catalogue locations (Wadati line per earthquake): ISC picks off by more than 3 s 2.4%,
   EMSC 1.2%.
4. **In most large errors the model has no S peak at the right time.** On the training and validation recordings,
   63% of the large errors have no candidate near the analyst S at all; even a perfect choice among the model's own
   candidates would leave 4.9% instead of 10.3%. No engine rule can therefore fix them.
5. **The late pick is not explained by the Moho reflection (SmS).** The lateness (median +2.75 s, growing with
   distance) does not follow the predicted SmS delay (rank correlation about -0.1, no better than shuffled).

## Conclusion for the report
The model detects Cyprus earthquakes and times the P reliably. Its S is usable at short distance, but between 50
and 150 km about 15% of the S (one in seven) are off by 2 s or more, mostly too late. Two fine-tuning runs on real analyst picks, the second with
three times more data in that range, did not reduce these errors. The limit is most likely in what the model sees
in these recordings, not in the quantity of examples. Which wave the model picks at these distances remains
unexplained.

## Future work
- Compare with established pickers (PhaseNet, EQTransformer) on the same recordings, to learn whether these errors
  can be avoided at all.
- Choose the S with the help of a multi-station location (needs 3 stations or more).
- Identify which phase the model picks when it is late (polarisation, amplitude, frequency content).
