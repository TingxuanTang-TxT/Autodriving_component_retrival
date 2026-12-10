# Autonomous-Driving Perception Component Retrieval and Substitution

This repository contains the taxonomy construction agents, the final taxonomy, the 3,059 collected component records, and the RQ1/RQ2 experiment code from the project report.

| Artifact | Location |
| --- | --- |
| Designer, Classifier, Refiner, MECE Validator, and Leaf Validator | [Agent runner](taxonomy/perception-mcpacific-v2/code/run.py) and [role prompts](taxonomy/perception-mcpacific-v2/code/prompts.py) |
| Later node refinement and review | [Node refinement and validation scripts](taxonomy/perception-mcpacific-v7/code/) and [independent node review](pipelines/experiment_ready/taxonomy_review.py) |
| Final taxonomy used in the experiments | [JSON](releases/experiment-20261205-9e5a36c11474/taxonomy.json), [tree](releases/experiment-20261205-9e5a36c11474/taxonomy_tree.txt), and [freeze metadata](releases/experiment-20261205-9e5a36c11474/taxonomy_freeze.json) |
| Frozen component corpus | [3,059 JSONL records](corpus/perception-v1/components.jsonl), [schema](corpus/perception-v1/component_schema.json), and [field coverage](corpus/perception-v1/evidence_coverage.json) |
| RQ1 retrieval and RQ2 removal evaluation | [Protocol and scripts](experiments/rq-independent-20261206/), [ranker](experiments/rq1-optimization-20261206/rq1_rank.py), and [retrieval engine](pipelines/experiment_ready/retrieval.py) |

## Rebuild the final taxonomy offline

From the repository root, use Python 3 to apply the final scope repairs to the included integrated tree and run the rule checks.

    python3 -B taxonomy/capability-scope-repair-2026-11-26/build.py
    python3 -B taxonomy/capability-scope-repair-2026-11-26/finalize.py
    cmp taxonomy/capability-scope-repair-2026-11-26/taxonomy.json releases/experiment-20261205-9e5a36c11474/taxonomy.json
    python3 -B taxonomy/capability-scope-repair-2026-11-26/validate.py

The frozen taxonomy has 88 nodes, 13 internal nodes, and 75 leaves. The construction runner and role prompts document the original model-assisted design and validation workflow. Repeating the historical LLM calls requires the original pilot inputs, evidence packets, model access, and, for embedding routing, the model files identified by the original runner. The offline rebuild above starts from the integrated tree.

## Reproduce the reported independent-query evaluation

The report's companion Codebase.zip provides the frozen experimental catalog and index, pinned evidence, rankings, and judgments. Extract it, install NumPy, and run the following from the extracted directory. The evaluation uses the frozen snapshot and runs offline.

    cd experiments/rq-independent-20261206
    shasum -a 256 -c protocol.sha256
    python3 -B generate.py
    python3 -B judge.py
    python3 -B score.py

The public component corpus contains metadata and upstream source and weight links. Model weights and upstream source snapshots remain with their original publishers and licenses.
