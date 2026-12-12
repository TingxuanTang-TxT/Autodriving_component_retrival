# Autonomous Driving Component Retrieval and Substitution

A taxonomy of 3,059 perception component releases. RQ1 tests retrieval against deployment requirements. RQ2 tests whether a compatible replacement can be found after the preferred component is removed.

## Repository contents

- [Component records and schema](data/collected/perception-v1/) and [held-out queries](data/processed/evaluation_queries.json)
- [Final taxonomy tree](taxonomy/final/taxonomy_tree.txt) and [JSON](taxonomy/final/taxonomy.json)
- [Taxonomy construction agents](multiagent/construction/) and [validation scripts](multiagent/validation/)
- [RQ1 and RQ2 evaluation scripts](experiments/evaluation/) and [evaluation protocol](experiments/evaluation/PROTOCOL.md)

## Check the taxonomy

From the repository root, rebuild the taxonomy and compare it with the released tree.

```bash
python3 multiagent/offline_rebuild/build.py
python3 multiagent/offline_rebuild/finalize.py
cmp multiagent/offline_rebuild/taxonomy.json taxonomy/final/taxonomy.json
python3 multiagent/offline_rebuild/validate.py
```

## Reproduce the experiments

The scripts use the frozen evaluation inputs: the retrieval index, pinned source evidence, and recorded judgments. Set `--bundle` to the root of this input directory. Both scripts run offline and write results to `runs/evaluation/`.

```bash
python3 -m pip install -r experiments/requirements.txt
python3 experiments/evaluation/generate_rankings.py --bundle /path/to/frozen-evaluation
python3 experiments/evaluation/score_rankings.py --bundle /path/to/frozen-evaluation
```
