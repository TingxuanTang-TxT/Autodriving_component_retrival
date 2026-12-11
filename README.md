# Autonomous-Driving Perception Component Retrieval and Substitution

| Directory | Contents |
| --- | --- |
| [`data/collected/`](data/collected/) | 3,059 frozen component records, schema, corpus manifest, and evidence coverage |
| [`data/processed/`](data/processed/) | Fixed pilot and evaluation queries |
| [`taxonomy/`](taxonomy/) | Final taxonomy in JSON and tree form, freeze metadata, and the input tree used for the offline rebuild |
| [`multiagent/`](multiagent/) | Designer, Classifier, Refiner, MECE Validator, Leaf Validator, and the construction and validation workflows |
| [`experiments/`](experiments/) | RQ1 reranker, shared retrieval code, and the joint RQ1 and RQ2 evaluation scripts |

## Research questions

- **RQ1.** How effectively can taxonomy-based retrieval identify components satisfying deployment requirements compared with keyword-based retrieval?
- **RQ2.** Can taxonomy help identify valid substitute components when a preferred component is unavailable or incompatible?

RQ1 uses BM25 as the keyword baseline and also compares pure LSA, Taxonomy+LSA, and constraint-aware reranking. RQ2 evaluates simulated unavailability by removing a verified preferred component and checking candidates against the original deployment requirements.

## Rebuild the taxonomy

Run from the repository root with Python 3.

```bash
python3 multiagent/offline_rebuild/build.py
python3 multiagent/offline_rebuild/finalize.py
cmp multiagent/offline_rebuild/taxonomy.json taxonomy/final/taxonomy.json
python3 multiagent/offline_rebuild/validate.py
```

The final taxonomy has 88 nodes, with 13 internal nodes and 75 leaves. The [construction runner](multiagent/construction/run.py) and [role prompts](multiagent/construction/prompts.py) contain the model-assisted workflow. A historical agent run requires the full corpus freeze manifest inputs, the pilot cohorts, source evidence, and access to the configured models.

## Reproduce the evaluation

Extract `Codebase.zip` attached to the project report. Use the extracted archive root as `--bundle`. It supplies the frozen catalog and retrieval index, pinned evidence, and judgments. The public repository supplies the query definitions and experiment code.

```bash
python3 -m pip install -r experiments/requirements.txt
shasum -a 256 -c experiments/evaluation/protocol.sha256
python3 experiments/evaluation/generate.py --bundle /path/to/extracted/codebase
python3 experiments/evaluation/score.py --bundle /path/to/extracted/codebase
```

The ranking and scoring runs are offline. Outputs go to `runs/evaluation/`. See the [evaluation protocol](experiments/evaluation/PROTOCOL.md) for eligibility, evidence labels, and metrics. Collected component records contain metadata and upstream links. Model weights remain with their original publishers.
