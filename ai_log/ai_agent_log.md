# AI Agent Log

Agent: Claude (Anthropic), used through the Claudian plugin in Obsidian with shell access to this project folder.
Prompts below are summarized and sanitized. Personal notes and unrelated conversation are left out.

## Session 1: December 7, 2026 (evening)

**My prompt (summary):** Build the pipeline from my approved proposal: official Cboe VIX daily data, target = VIX close 5 trading days ahead, persistence and linear autoregression baselines, one gradient boosting model, chronological train/validation/test split (train 1990 to 2014, validation 2015 to 2019, test 2020 to November 2026), no random splits, no leakage, one entry point, fixed seed, results saved to files. I approved the split before any results were produced.

**What the agent produced:**
- A Python 3.12 environment with pinned packages (`requirements.txt`).
- `src/` modules for data download and freezing, features, models, evaluation, and plots, plus `run_all.py`.
- A data checksum and manifest so the test set cannot change silently.
- A first run, then a second run to confirm identical output files.

**Issues found and fixed during the session:**
- The Mac's default Python had broken packages (wrong processor architecture). The agent created a separate environment.
- Linear regression printed divide/overflow warnings. The agent identified these as false warnings from NumPy 2 on Apple's math library, silenced only those, and added checks that every prediction is a finite number.
- Added persistence to the validation table so the tuning results can be compared with the simplest baseline.

**What I kept / what I changed by hand:**
<!-- CRISTIAN WRITES: after reviewing each file, note what you kept, what you changed, and anything you asked the agent to redo. -->
