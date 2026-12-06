# Autonomous-driving perception component retrieval and substitution

[Download the Python evaluation source](Evaluation_Code.zip). It includes the ranking methods, candidate generation, and scoring code. The public repository distributes source code and instructions. The frozen corpus, evidence excerpts, query annotations, and results are available in the reproducibility attachment supplied with the report.

To reproduce the evaluation, extract the report's reproducibility attachment, then run these commands from the extracted directory with Python 3 and NumPy installed.

    cd experiments/rq-independent-20261206
    shasum -a 256 -c protocol.sha256
    python3 -B generate.py
    python3 -B judge.py
    python3 -B score.py

The evaluation runs offline and uses the frozen retrieval index and pinned evidence. The report attachment contains the annotation rules and data required by the evaluation.
