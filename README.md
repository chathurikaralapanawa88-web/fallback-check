# When can a simulator stand in for a quantum computer?

A quantum computer is not always available. A simulator can answer instead, but the real device might have led to a different decision. This project estimates that risk, and asks **how much data and device noise a machine learning model needs before it beats a simple rule**.

## Install

```bash
pip install fallback-check
```

## Test on real quantum computers

The tool was tested on public results from three quantum computers: 12 circuits, each run in 7 sessions per machine. It learned from sessions 1 to 3 and was tested on sessions 4 to 7.

| Machine | Test runs | Simulator decision wrong | Marked `PROVISIONAL` | Of these, wrong |
|---|---|---|---|---|
| IBM Kingston (used to develop the method) | 48 | 13 | 32 | 0 |
| IBM Marrakesh | 48 | 17 | 28 | 0 |
| IQM Garnet | 48 | 20 | 24 | 1 |

On the two machines not used in development, trusting the simulator every time was wrong in 37 of 96 runs. The tool accepted 52 of them and 1 was wrong. That run was a sudden failure on Garnet: a circuit that usually succeeds in 85 to 94% of shots reached 56%. **The tool cannot foresee sudden failures.**

With nine thresholds from 0.50 to 0.90, 0 of 148 accepted decisions were wrong on Marrakesh, but 10 of 156 (6.4%) on Garnet, which is above the 5% limit. These counts reuse the same runs, so they are not independent.

- The simulator side is drawn from the exact answer of each circuit, with the same number of shots.
- The hit is the correct answer of each circuit, or all zeros or all ones for GHZ circuits.
- The same 12 circuits appear in the history and in the test.
- Version 0.2 refused all of these runs. Version 0.3 also estimates how much the noise level changes from day to day.

Data: [qbench](https://github.com/asif-saad/qbench) by Asif Mohammed Saad ([paper](https://arxiv.org/abs/2612.15947)), CC BY 4.0. `data/real_devices.csv` holds counts taken from its raw records, plus the simulator column added here.

## Machine learning pipeline

New in version 0.4. A learned model replaces the noise formula only if it is clearly better on later data.

| Step | What it does |
|---|---|
| Data | Rejects impossible or duplicate rows, with the reason |
| Features | Shots, qubits, gates, distance from the threshold, expected device result |
| Train | Logistic regression and random forest |
| Evaluate | Predicts each session from earlier sessions only |
| Gate | Keeps the formula unless a model has a clearly lower Brier score and at most 5% wrong |
| Register | Saves each version with its data and scores |
| Serve | Python and a web API |
| Monitor | Finds machines that no longer behave like their history |

Sessions 4 to 7 of the real data were treated as the future, with nine thresholds from 0.50 to 0.90. Always trusting the simulator would be wrong in 586 of 1,296 decisions.

| Method | Accepted | Wrong | Brier score (lower is better) |
|---|---|---|---|
| **Noise formula (chosen by the gate)** | 493 | 8 (1.6%) | **0.0462** |
| Random forest | 366 | 9 (2.5%) | 0.0476 |
| Logistic regression | 382 | 5 (1.3%) | 0.0621 |

**Machine learning did not win here.** The random forest was not clearly different from the formula, and logistic regression was worse. All 8 wrong decisions were on Garnet, where they are 6.8% of 118 accepted. Six of them are one failed run counted at six thresholds.

### Control circuits

A few known circuits from the same day can show that a machine is having a bad day. If one falls 2 standard deviations or more below its expected result, the tool answers `ABSTAIN`.

| Controls | Accepted | Wrong |
|---|---|---|
| None | 493 | 8 |
| 3 random (mean) | 448 | 4.2 |
| 5 random (mean) | 431 | 2.3 |
| 11 | 419 | 0 |

**This check was added after seeing the errors in this same data, so it still needs a test on new data.** Zero errors here does not promise zero errors later. With a limit of 3 standard deviations, 1 of 427 was wrong.

```bash
fallback-check train data/real_devices.csv
fallback-check monitor new_runs.csv      # exit code 2 means drift: check the machine, then train again
uvicorn fallback_check.api:app           # needs: pip install "fallback-check[api]"
python experiments/replay_pipeline.py    # repeats the results above
```

Add controls to a single check with `fallback-check assess ... --controls today.csv`. The web API has no login, so do not open it to the internet as it is. Nothing collects new device data or retrains by itself.

The rest of this page is about simulated devices.

## Main findings on simulated devices

1. **A small noise formula did better than machine learning at every noise level tested.** It has two parameters. With 24 training pairs at 1% noise, 2.1% of its accepted decisions were wrong. A random forest reached 2.4% with 3,200 pairs.
2. **Without device noise, machine learning never beat the simple rule.** The only difference between two runs is then random sampling.
3. **More noise makes learning worthwhile sooner.** The random forest needed 1,600 pairs at 0.5% noise, 48 at 1% and 24 at 4% to beat the simple rule.
4. **Machine learning won when the device had an error the formula cannot describe.** With a large rotation error, the random forest passed the formula between 200 and 400 pairs.

![Wrong decisions by number of training pairs](https://raw.githubusercontent.com/chathurikaralapanawa88-web/fallback-check/main/results/training_pairs.png)

*Each method accepts the 80% of test pairs it finds safest. Lines are means over 100 repeats and bands are 95% intervals of the mean.*

## The decision

Run a circuit, count how often every qubit reads 1, and divide by the number of shots. The decision is "yes" at 60% or above. A simulator run and a device run disagree when one says yes and the other says no.

| Method | How it ranks risk |
|---|---|
| Simple rule | Distance from 60%, times the square root of shots |
| Noise formula | Signal loss per two-qubit gate and per qubit, fitted to past pairs |
| Logistic regression, random forest | Learned from past pairs |

## Training pairs needed to beat the simple rule

| Device | Noise formula | Random forest | Logistic regression |
|---|---|---|---|
| No noise | never | never | never |
| Noise 0.5% | 24 | 1,600 | 800 |
| Noise 1% | 24 | 48 | 200 |
| Noise 2% | 24 | 48 | 48 |
| Noise 4% | 24 | 24 | 24 |
| Noise 1%, rotation error 0.05 rad | 24 | 800 | 800 |
| Noise 1%, rotation error 0.10 rad | 24 | 200 | 400 |

The smallest size tested was 24. "Beats" means the 95% interval of the mean difference is below zero at that size and at every larger one.

## Check of the tool on simulated devices

200 repeats each, with a 5% risk limit and histories of 24, 96 and 400 pairs:

| Device | Wrong among `PROVISIONAL` | Refused because the formula does not fit |
|---|---|---|
| Noise 0 to 2% | 0.5 to 0.8% | 0% |
| Noise 4% | 0.5 to 0.7% | 0% |
| Noise 1%, rotation error 0.05 to 0.10 rad | 0.7 to 1.6% | 0 to 3% |
| Noise 1%, rotation error 0.20 rad | 6.5% where not refused | 95 to 100% |

With the 0.20 rad error and no refusal, about 6.4% would be wrong, which is above the limit. Refusing stops almost all of these cases, but 24 pairs can miss some.

## Limitations

- The formula has the same shape as the simulated noise, which favours it. The rotation tests were added after the first results to check this.
- In the simulated study, noise ratios and drift are assumptions, not values from a real device.
- The real test covers 12 circuits on 3 machines over five weeks. It does not show how the tool behaves on other circuits or machines.
- Simulated circuits have 1 to 3 qubits and real ones 3 to 8. At this size the exact answer can be calculated, so a real user would need no simulator shots.
- The simulated study tested one threshold (60%) and one acceptance level (80%).
- Agreeing with a device does not make a decision scientifically correct.

## Use it

Judge a new simulator result. The history file holds past pairs from the same device:

```bash
fallback-check assess --hits 605 --shots 1000 --qubits 2 --cx 1 --history examples/history.csv
```

| Status | Meaning |
|---|---|
| `PROVISIONAL` | The estimated risk is below the limit (5% unless you change it). Use the simulator decision for now. |
| `RECHECK` | The risk is too high. Wait for the device. |
| `ABSTAIN` | There is not enough evidence, so the risk is `null`. The reason says why: no history, too few pairs, a circuit unlike the history, a formula that does not fit, or failed controls. |

Use the number of measured qubits, and the two-qubit gates in the circuit the device really ran. If more than one bit string counts as a hit, add `--outcomes`. The lowest risk the tool reports is 1 / (pairs + 2), because a short history cannot rule out a rare failure.

`examples/history.csv` is synthetic. Replace it with real pairs before using the tool on a real device.

Compare two runs in Python:

```python
from fallback_check import compare_pair

compare_pair({"11": 61, "00": 39}, {"11": 59, "00": 41}, event="11")
# "disagree": True, because 61% passes the 60% threshold and 59% does not
```

Work on the code, and repeat the study (about 20 minutes on 2 CPUs):

```bash
git clone https://github.com/chathurikaralapanawa88-web/fallback-check && cd fallback-check
pip install -e ".[dev]"
pytest
python experiments/check_real_devices.py
python experiments/run_study.py
python experiments/run_study.py --noise 0.01 --over-rotation 0.05 --out results/rotation_0.05.csv
python experiments/run_study.py --noise 0.01 --over-rotation 0.10 --out results/rotation_0.10.csv
python experiments/summarize.py
python experiments/make_figure.py
python experiments/check_policy.py
```

The number of worker processes does not change the results. The plan is in [docs/STUDY_PLAN.md](https://github.com/chathurikaralapanawa88-web/fallback-check/blob/main/docs/STUDY_PLAN.md).

## Related work

- [Accuracy, Decision Risk, and Sampling Cost in Quantum Error Mitigation](https://arxiv.org/abs/2607.02888) (2026)
- [Quantum circuit fidelity estimation using machine learning](https://arxiv.org/abs/2212.00677) (2022)
- [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) (2017)

This is a short list, not a full literature review, so no claim of novelty is made.

## License

[MIT](https://github.com/chathurikaralapanawa88-web/fallback-check/blob/main/LICENSE) for the code and text, CC BY 4.0 for `data/real_devices.csv`. Code and text were developed with help from Claude, an AI assistant.
