# labari

One sub-1B model, four Nigerian languages (Hausa, Igbo, Nigerian Pidgin, Yoruba), two jobs on the
same news article: topic classification and headline generation. Built for the Data Science
Nigeria AI Bootcamp LLM Track.

The full plan — architecture, component specs, milestones, and rules — lives in
[`docs/SPEC.md`](docs/SPEC.md). The competition brief is in
[`docs/DSN_LLM_Track_Project_Brief.pdf`](docs/DSN_LLM_Track_Project_Brief.pdf).

Do not download MasakhaNEWS directly; use only the `train.csv`, `dev.csv`, `test.csv` files
provided on the competition's Kaggle page (see the rules in `docs/SPEC.md`, section 1.4).

## Setup

```
make setup         # core + dev dependencies
make setup-train   # adds torch, transformers, peft and friends
make test
make lint
```
