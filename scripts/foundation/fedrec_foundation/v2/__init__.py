"""Protocol v2 of the thesis experiments (2026-12).

Lives next to the original foundation contract, which it does not change:

- split with a validation item (test = latest, validation = second-latest);
- a training-item table without the validation and test items, so that a
  training sampler excluding it can draw them (no test-item leak);
- one fixed evaluation list per user and target, independent of round,
  method and run seed;
- one ranking rule with a seeded random tie-break.
"""
