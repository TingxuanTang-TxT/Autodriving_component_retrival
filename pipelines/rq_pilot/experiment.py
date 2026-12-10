#!/usr/bin/env python3
"""Offline RQ pilot. Generate candidate pools, or score supplied human judgments."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import json
import math
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'experiment_ready'))
from common import jsonl, read, sha, snapshot_path, write, write_rows
from retrieval import Retriever, assess, tokens

METHODS = ('taxonomy', 'bm25', 'vector')
STATUSES = {'pass', 'fail', 'unknown'}
K = 10


def raw_documents(records):
    for record in records:
        fields = [record.get(key) for key in (
            'name', 'family', 'admission_task', 'declared_sensors',
            'selected_entrypoint', 'technical_attributes',
        )]
        yield Counter(tokens(json.dumps(fields, ensure_ascii=False)))


def bm25(documents, text):
    terms = set(tokens(text))
    n = len(documents)
    df = Counter(term for doc in documents for term in terms.intersection(doc))
    lengths = [sum(doc.values()) for doc in documents]
    avg = sum(lengths) / n
    idf = {term: math.log1p((n - df[term] + .5) / (df[term] + .5)) for term in terms}
    scores = []
    for doc, length in zip(documents, lengths):
        norm = 1.2 * (.25 + .75 * length / avg)
        scores.append(sum(idf[t] * doc[t] * 2.2 / (doc[t] + norm)
                          for t in sorted(terms.intersection(doc))))
    return scores


def relation(first, second, nodes):
    if len(first) < 2 or len(second) < 2:
        return 'unresolved'
    if nodes[first[-1]]['children'] or nodes[second[-1]]['children']:
        return 'unresolved'
    if first == second:
        return 'same_leaf'
    if first[:-1] == second[:-1]:
        return 'sibling_leaf'
    return 'other_leaf'


def generate(snapshot, output):
    retriever = Retriever(snapshot)
    records = {row['component_id']: row for row in retriever.records}
    paths = {cid: row['classifier_proposal']['proposed_path'] for cid, row in records.items()}
    docs = list(raw_documents(retriever.records))
    scenarios = read(HERE / 'queries.json')
    runs, pairs, comparisons = [], [], []
    pool = {}
    for scenario in scenarios:
        qid = scenario['id']
        query = {'text': scenario['scenario'], 'must': scenario['must'], 'prefer': {}}
        if 'latency_context' in scenario:
            query['latency_context'] = scenario['latency_context']
        anchor = scenario.get('preferred_candidate')
        if anchor and anchor not in records:
            raise ValueError(f'Unknown preferred candidate {anchor}')
        ranking = {}
        for method in METHODS:
            if method == 'bm25':
                values = bm25(docs, query['text'] + ' ' + json.dumps(query['must']))
                candidates = sorted(
                    ((cid, val) for cid, val in zip(records, values)
                     if assess(records[cid], retriever.audits.get(cid), query)['status'] != 'fail'),
                    key=lambda item: (-item[1], item[0]),
                )
            else:
                result = retriever.search(query, method, k=K + 1)
                candidates = sorted(
                    [(row['component_id'], row['score']) for row in result['matches'] + result['needs_review']],
                    key=lambda item: (-item[1], item[0]),
                )
            ranking[method] = candidates
            runs.append({'query_id': qid, 'method': method, 'results': [
                {'component_id': cid, 'score': score} for cid, score in candidates[:K]
            ]})
            if anchor:
                pairs.append({'query_id': qid, 'method': method, 'preferred_candidate': anchor, 'results': [
                    {'component_id': cid, 'score': score,
                     'proposed_leaf_relation': relation(paths[anchor], paths[cid], retriever.tax['nodes'])}
                    for cid, score in [item for item in candidates if item[0] != anchor][:K]
                ]})
        if anchor:
            strata = defaultdict(list)
            family = records[anchor]['family']
            for cid in sorted(records):
                if cid != anchor and records[cid]['family'] != family:
                    level = relation(paths[anchor], paths[cid], retriever.tax['nodes'])
                    strata[level].append(cid)
            for level in ('same_leaf', 'sibling_leaf', 'other_leaf'):
                rng = random.Random(qid + '/' + level)
                sample = rng.sample(strata[level], min(3, len(strata[level])))
                comparisons.append({'query_id': qid, 'preferred_candidate': anchor,
                                    'proposed_leaf_relation': level, 'available': len(strata[level]),
                                    'component_ids': sample})
        ids = {cid for ranked in ranking.values() for cid, _ in ranked[:K]}
        if anchor:
            ids.add(anchor)
            ids.update(row['component_id'] for run in pairs if run['query_id'] == qid for row in run['results'])
            ids.update(cid for case in comparisons if case['query_id'] == qid for cid in case['component_ids'])
        for cid in sorted(ids):
            record = records[cid]
            pool[qid, cid] = {
                'query_id': qid, 'component_id': cid, 'scenario': query['text'],
                'mandatory_constraints': query['must'], 'latency_context': query.get('latency_context'),
                'component_name': record['name'], 'repository': record['repository'],
                'release_revision': record['release_revision'], 'selected_entrypoint': record['selected_entrypoint'],
                'weights': record.get('weights'), 'config': record.get('config'),
                'source_refs': [{'source_id': sid, **retriever.source_meta[sid]} for sid in record['evidence_source_ids']],
                'judgments': {field: None for field in ['inference_boundary', *query['must']]},
                'evidence_by_field': {},
            }
    judgments = sorted(pool.values(), key=lambda row: (row['query_id'], row['component_id']))
    write_rows(output / 'rq1_rankings.jsonl', runs)
    write_rows(output / 'rq2_rankings.jsonl', pairs)
    write_rows(output / 'rq2_leaf_samples.jsonl', comparisons)
    write_rows(output / 'annotation_template.jsonl', judgments)
    report = {
        'snapshot': str(snapshot), 'snapshot_fingerprint': read(snapshot/'fingerprint.json'),
        'retrieval_index_sha256': sha((snapshot/'retrieval_index/manifest.json').read_bytes()),
        'query_sha256': sha((HERE/'queries.json').read_bytes()), 'method_names': METHODS,
        'queries': len(scenarios), 'rq1_rankings': len(runs),
        'rq2_provisional_cases': sum(bool(q.get('preferred_candidate')) for q in scenarios),
        'rq2_rankings': len(pairs), 'labeling_rows': len(judgments),
        'human_labels_supplied': 0, 'metrics': None,
        'mapping_protocol': 'frozen LLM proposals for routing and taxonomy distances',
        'api_calls': 0, 'runtime_executions': 0,
    }
    write(output / 'summary.json', report)
    return report


def score(output, labels):
    template = {(r['query_id'], r['component_id']): r for r in jsonl(output/'annotation_template.jsonl')}
    judgments = {}
    for row in jsonl(labels):
        key = row['query_id'], row['component_id']
        values = row['judgments']
        if key not in template or key in judgments or set(values) != set(template[key]['judgments']):
            raise ValueError(f'Invalid label key or fields {key}')
        evidence = row.get('evidence_by_field', {})
        for field, status in values.items():
            if status is not None and status not in STATUSES:
                raise ValueError(f'Invalid field judgment {key} {field}')
            if status in {'pass', 'fail'} and not evidence.get(field):
                raise ValueError(f'Missing evidence locator {key} {field}')
        judgments[key] = (
            'fail' if 'fail' in values.values() else
            'pass' if all(v == 'pass' for v in values.values()) else 'unknown'
        )

    def label(qid, cid):
        return judgments.get((qid, cid), 'unknown')

    def coverage(run, k):
        qid = run['query_id']
        return [label(qid, r['component_id']) for r in run['results'][:k]]

    def dcg(binary):
        return sum(value / math.log2(i + 2) for i, value in enumerate(binary))

    rq1 = []
    for run in jsonl(output/'rq1_rankings.jsonl'):
        positives = sum(label(qid, cid) == 'pass' for qid, cid in template if qid == run['query_id'])
        for k in (1, 5, 10):
            statuses = coverage(run, k)
            hits = statuses.count('pass')
            complete = 'unknown' not in statuses
            pool_complete = all(label(qid, cid) != 'unknown' for qid, cid in template if qid == run['query_id'])
            rq1.append({'query_id': run['query_id'], 'method': run['method'], 'k': k,
                        'unknown_in_top_k': statuses.count('unknown'),
                        'precision_at_k': hits/k if complete else None,
                        'pooled_recall_at_k': hits/positives if pool_complete and positives else None,
                        'pooled_ndcg_at_k': dcg([s == 'pass' for s in statuses])/dcg([1]*min(k, positives))
                        if pool_complete and positives else None})
    rq2 = []
    for run in jsonl(output/'rq2_rankings.jsonl'):
        eligible = label(run['query_id'], run['preferred_candidate'])
        for k in (1, 5, 10):
            statuses = coverage(run, k)
            result = None if eligible != 'pass' else (
                True if 'pass' in statuses else None if 'unknown' in statuses else False
            )
            rq2.append({'query_id': run['query_id'], 'method': run['method'], 'k': k,
                        'preferred_candidate_judgment': eligible, 'has_valid_alternative': result})
    strata = []
    for case in jsonl(output/'rq2_leaf_samples.jsonl'):
        qid = case['query_id']
        eligible = label(qid, case['preferred_candidate'])
        counts = Counter(label(qid, cid) for cid in case['component_ids'])
        strata.append({**case, 'preferred_candidate_judgment': eligible,
                       'candidate_judgments': dict(counts),
                       'valid_rate': counts['pass']/len(case['component_ids'])
                       if eligible == 'pass' and case['component_ids'] and not counts['unknown'] else None})
    rq1_summary, rq2_summary = [], []
    for method in METHODS:
        for k in (1, 5, 10):
            first = [row for row in rq1 if row['method'] == method and row['k'] == k]
            second = [row for row in rq2 if row['method'] == method and row['k'] == k]
            stats = {'method': method, 'k': k}
            for field in ('precision_at_k', 'pooled_recall_at_k', 'pooled_ndcg_at_k'):
                values = [row[field] for row in first if row[field] is not None]
                stats[field] = {'mean': sum(values)/len(values) if values else None, 'queries_scored': len(values)}
            rq1_summary.append(stats)
            values = [row['has_valid_alternative'] for row in second if row['has_valid_alternative'] is not None]
            rq2_summary.append({'method': method, 'k': k,
                                'valid_replacement_rate': sum(values)/len(values) if values else None,
                                'cases_scored': len(values),
                                'preferred_cases_passed': sum(row['preferred_candidate_judgment'] == 'pass' for row in second)})
    metrics = {'labels_loaded': len(judgments), 'determinate_component_judgments': sum(value != 'unknown' for value in judgments.values()),
               'rq1_summary': rq1_summary, 'rq2_summary': rq2_summary,
               'rq1_by_query': rq1, 'rq2_by_query': rq2, 'rq2_leaf_comparisons': strata}
    write(output/'metrics.json', metrics)
    return {key: metrics[key] for key in ('labels_loaded', 'rq1_summary', 'rq2_summary')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'score'))
    parser.add_argument('--snapshot')
    parser.add_argument('--output', type=Path, default=HERE.parent.parent/'experiments'/'rq-pilot-20261205')
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    if args.command == 'generate':
        result = generate(snapshot_path(args.snapshot), args.output)
    else:
        if args.labels is None:
            parser.error('score requires --labels')
        result = score(args.output, args.labels)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
