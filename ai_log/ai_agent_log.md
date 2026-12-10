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

## Session 2: December 7 to 9, 2026 (same agent, supporting work)

- **Deadline and Canvas checks.** The agent read my Canvas assignment pages and announcements to confirm the project requirements, the rubric weights, and the deadline.
- **Slide guide.** The agent wrote an outline for six slides (what each slide should cover, which numbers and charts to use). It did not write the slide text.
- **Presentation review.** The agent reviewed two versions of my slide deck and flagged: the missing "Why Cboe?" answer, a typo, no GitHub link, and instruction text left in the speaker notes. I fixed these.
- **Demo preparation.** The agent wrote the steps for running `run_all.py` live and a short explanation of each printed line.
- **Publishing.** With my approval, the agent created the public GitHub repository, pushed the code and results, and later pushed the slides and my README edits.

## Other AI use (disclosure)

- **Code.** All code in `src/` and `run_all.py` was written by the Claude agent under the course policy that allows AI-generated code. I reviewed and ran it, and I am responsible for being able to explain it.
- **Slides and speaker notes.** ChatGPT assisted with the slides and speaker notes. I revised them and checked the numbers against the files in `results/`.
- **README.** ChatGPT drafted the initial README narrative. The revised README (commits 62a3967 and 6236f75) was developed from my responses to a question-and-answer interview, followed by ChatGPT editing and technical clarification.
- **Report.** ChatGPT drafted the report and edited my revisions. I reviewed it against the results files.
- **Reflection.** ChatGPT assisted with the reflection below.

This writing should not be described as entirely independent student writing.

**What I kept / what I changed by hand:**

Throughout this project, I've come to appreciate the difference between being able to produce a working machine learning model and actually understanding the methodology behind it. I revisited several concepts and worked through my README and report with ChatGPT to better reflect my own understanding, using AI for drafting, editing and technical clarification. In the future, I'd like to be more hands-on at each stage of development rather than focusing primarily on the final results.
