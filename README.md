# Autonomous-Driving Perception Component Retrieval and Substitution

The project organizes 3,059 perception component releases by task and public inference interface. RQ1 compares retrieval methods for a fixed set of deployment requirements. RQ2 evaluates documented replacements after the preferred component is removed.

## Project files

| Artifact | Location |
| --- | --- |
| Frozen component records, schema, and evidence coverage | [Collected data](data/collected/perception-v1/) |
| The 12 held-out evaluation queries and five planned removals | [Evaluation queries](data/processed/evaluation_queries.json) |
| The 88-node taxonomy used in the report | [Taxonomy tree](taxonomy/final/taxonomy_tree.txt) and [taxonomy JSON](taxonomy/final/taxonomy.json) |
| Designer, Classifier, Refiner, MECE Validator, and Leaf Validator | [Agent runner](multiagent/construction/run_taxonomy_agents.py) and [role prompts](multiagent/construction/prompts.py) |
| RQ1 retrieval and RQ2 replacement rankings | [Generate rankings](experiments/evaluation/generate_rankings.py) |
| Evidence-backed matches, precision bounds, and replacement results | [Score rankings](experiments/evaluation/score_rankings.py) |
| Constraint-aware reranking | [Reranker implementation](experiments/rq1/constraint_reranker.py) |

## Rebuild and check the taxonomy

These offline commands use the public repository files. The rebuild applies the final scope rules to the included intermediate tree. The comparison checks that the rebuilt JSON matches the frozen final taxonomy. The validator exercises 32 synthetic rule checks.

```bash
python3 multiagent/offline_rebuild/build.py
python3 multiagent/offline_rebuild/finalize.py
cmp multiagent/offline_rebuild/taxonomy.json taxonomy/final/taxonomy.json
python3 multiagent/offline_rebuild/validate.py
```

Historical agent runs require the original pilot inputs, source evidence, and configured models.

## Reproduce the RQ1 and RQ2 evaluation

Full replay uses the separate frozen evaluation archive, `Codebase.zip`, which contains the retrieval index, pinned evidence, and recorded judgments. Its extracted root is the value of `--bundle`.

```bash
python3 -m pip install -r experiments/requirements.txt
shasum -a 256 -c experiments/evaluation/protocol.sha256
python3 experiments/evaluation/generate_rankings.py --bundle /path/to/extracted/codebase
python3 experiments/evaluation/score_rankings.py --bundle /path/to/extracted/codebase
```

The scripts operate offline and save the RQ1 rankings, RQ2 replacement rankings, and score summary to `runs/evaluation/`. The [evaluation protocol](experiments/evaluation/PROTOCOL.md) defines the cutoffs, evidence labels, and rules for determining which removal scenarios qualify for scoring.
