# When can a simulator stand in for a quantum computer?

A quantum computer is not always available. A simulator can answer instead, but the real device might have led to a different decision. This project estimates that risk, and asks **how much data and device noise a machine learning model needs before it beats a simple rule**.

All data here are synthetic. The "device" is a simulator with noise. Nothing has been tested on quantum hardware yet.

## Main findings

1. **A small noise formula did better than machine learning at every noise level tested.** It has two parameters. With 24 training pairs at 1% noise, 2.1% of its accepted decisions were wrong. A random forest reached 2.4% with 3,200 pairs.
2. **Without device noise, machine learning never beat the simple rule.** The only difference between two runs is then random sampling.
3. **More noise makes learning worthwhile sooner.** The random forest needed 1,600 pairs at 0.5% noise, 48 at 1% and 24 at 4% to beat the simple rule.
4. **Machine learning won when the device had an error the formula cannot describe.** With a large rotation error, the random forest passed the formula between 200 and 400 pairs.

![Wrong decisions by number of training pairs](results/training_pairs.png)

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

## Can the tool be trusted?

Tested on simulated devices, 200 repeats each, with a 5% risk limit:

| Device | Wrong among `PROVISIONAL` | Refused because the formula does not fit |
|---|---|---|
| Noise 0 to 2% | 0.5 to 1.1% | 0% |
| Noise 4% | 0.7 to 1.1% | 0 to 7% |
| Noise 1%, rotation error 0.05 to 0.10 rad | 0.8 to 1.8% | 0 to 6% |
| Noise 1%, rotation error 0.20 rad | 6.7% where not refused | 96 to 100% |

Ranges cover histories of 24, 96 and 400 pairs. With the 0.20 rad error and no fit check, 6.3 to 6.4% would be wrong, which is above the limit. The fit check stops almost all of these cases, but 24 pairs can miss some. Its cut-off was chosen on one set of random devices and these numbers come from another.

## Limitations

- The formula has the same shape as the simulated noise, which favours it. The rotation tests were added after the first results to check this.
- Noise ratios and drift are assumptions, not values from a real device.
- Circuits have 1 to 3 qubits. At this size the exact answer can be calculated, so a real user would need no simulator shots.
- One threshold (60%) and one acceptance level (80%) were tested.
- Agreeing with a device does not make a decision scientifically correct.

## Use it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Judge a new simulator result. The history file holds past pairs from the same device:

```bash
fallback-check assess --hits 605 --shots 1000 --qubits 2 --cx 1 --history examples/history.csv
```

| Status | Meaning |
|---|---|
| `PROVISIONAL` | The estimated risk is below the limit (5% unless you change it). Use the simulator decision for now. |
| `RECHECK` | The risk is too high. Wait for the device. |
| `ABSTAIN` | There is not enough evidence, so the risk is `null`. The reason says why: no history, too few pairs, a circuit unlike the history, or a formula that does not fit. |

`examples/history.csv` is synthetic. Replace it with real pairs before using the tool on a real device.

Compare two runs in Python:

```python
from fallback_check import compare_pair

compare_pair({"11": 61, "00": 39}, {"11": 59, "00": 41}, event="11")
# "disagree": True, because 61% passes the 60% threshold and 59% does not
```

Repeat the study (about 20 minutes on 2 CPUs):

```bash
python experiments/run_study.py
python experiments/run_study.py --noise 0.01 --over-rotation 0.05 --out results/rotation_0.05.csv
python experiments/run_study.py --noise 0.01 --over-rotation 0.10 --out results/rotation_0.10.csv
python experiments/summarize.py
python experiments/make_figure.py
python experiments/check_policy.py
```

The number of worker processes does not change the results. The plan is in [docs/STUDY_PLAN.md](docs/STUDY_PLAN.md).

## Related work

- [Accuracy, Decision Risk, and Sampling Cost in Quantum Error Mitigation](https://arxiv.org/abs/2607.02888) (2026)
- [Quantum circuit fidelity estimation using machine learning](https://arxiv.org/abs/2212.00677) (2022)
- [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) (2017)

This is a short list, not a full literature review, so no claim of novelty is made.

## License

[MIT](LICENSE). Code and text were developed with help from Claude, an AI assistant.
