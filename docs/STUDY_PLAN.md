# Study plan

Written before the full study was run.

## Question

When a quantum computer is not available, a simulator result can be used for now. A learned model can estimate the risk that the real device would lead to a different decision. **How much paired data, and how much device noise, does the learned model need before it beats a simple rule?**

## Decision

Run a circuit, count how often every qubit reads 1, and divide by the shots. The decision is "yes" at 0.60 or above. A pair disagrees when the simulator run and the device run give different decisions.

## Data

All data are synthetic. The "device" is a simulator with noise. No quantum hardware is used.

- Circuits: 1, 2 or 3 qubits, with 0 to 12 two-qubit gates. Extra gates come in pairs that cancel, so they add noise but not a new answer.
- Ideal event probability: uniform from 0.35 to 0.85.
- Shots: 100 and 1,000. Each setting gives 4 pairs.
- Noise level `e`: 0, 0.5%, 1%, 2% and 4%. Two-qubit gate error is `e`, one-qubit gate error `e/10`, readout error `1.3e` for a 1 and `0.7e` for a 0. These ratios are assumptions.
- Drift: each pair multiplies all errors by a random factor (log-normal, sigma 0.2). No method is told this factor.

## Methods

1. **Accept all**: always use the simulator decision.
2. **Distance**: distance from 0.60.
3. **Scaled distance**: distance times the square root of shots. This is the simple rule to beat.
4. **Noise formula**: two noise parameters fitted to the training pairs, then a normal approximation for the risk.
5. **Logistic regression**: the main learned model.
6. **Random forest**: a second learned model.
7. **Best possible**: uses the true probabilities. It shows the limit and cannot be used in practice.

If the training pairs hold fewer than 2 disagreements or fewer than 2 agreements, a learned model falls back to scaled distance.

## Measure

Each method accepts the 80% of test pairs it finds safest. The score is the share of accepted pairs that disagree. Test circuits never appear in training.

Training sizes: 24, 48, 96, 200, 400, 800, 1,600 and 3,200 pairs. 100 repeats, each with new training and test circuits.

## Rule for "beats"

A method beats scaled distance at a training size when the 95% interval of the mean difference is below zero at that size and every larger size.

## Added after the first results

The noise formula has the same shape as the simulated noise, which favours it. A second test gives the device an error the formula cannot describe: every rotation turns 0.05 or 0.10 radians too far, with noise at 1%. Everything else stays the same. This test was planned after seeing the first results.
