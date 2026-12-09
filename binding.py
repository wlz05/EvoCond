# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Read real binding events or externally collected paired diagnostic receipts.'
import argparse
from collections import Counter, defaultdict
from itertools import combinations, islice, product
import json
from pathlib import Path
import random
import re
from control.binding import FORMAT
from control.contracts import publish, relative, strict_json
from control.evidence import OPERAND_PROBE_MODES, SOURCE_ARMS, SOURCE_PROBE_FORMAT, SOURCE_TRACE_FORMAT, SOURCE_UNSCORED
from control.evidence import _fields, _pointer, canonical_hash, operand_probe, source_cases, validate_record
from control.stage import BINDING_MODES
from control.outcomes import FORMAT as OUTCOME_FORMAT
from bootstrap import artifact_rows
from convert import question_hash
from judge import digest, text_hash
from report import paired_summary
from splits import file_digest
CELLS = ('semantic.reject', 'semantic.rebind', 'structural.reject', 'structural.rebind')
SOURCE_CANDIDATES = 'evocond_source_candidates_v1'
SOURCE_GOLD = 'evocond_source_gold_v1'
SOURCE_FIELD_LIMIT = 24
SOURCE_PAIR_LIMIT = 8
def rows(path):
    yield from artifact_rows(path)
def events(records):
    counts = Counter()
    seen = set()
    for row in records:
        key = (row.get('arm'), row.get('episode_id'))
        if row.get('format') != FORMAT or key in seen or not row.get('episode_id') or not row.get('task_id'):
            raise ValueError('Missing or duplicate identified binding episode')
        seen.add(key)
        if row.get('collection_branch'):
            raise ValueError('Branch and deployment events must be analyzed separately')
        counts['episodes'] += 1
        if type(row.get('task_success')) is bool:
            counts['known_final_outcomes'] += 1
            counts['correct'] += int(row['task_success'])
        for audit in row['audits']:
            counts['proposed_calls'] += 1
            counts['disabled_calls'] += audit['strategy'] == 'disabled'
            counts['covered_calls'] += bool(audit.get('covered_fields'))
            counts['before_conflicts'] += audit['before']['decision'] == 'conflict'
            counts['after_unknown'] += audit['after']['decision'] == 'unknown'
            counts['rewritten_calls'] += bool(audit['changed'])
            counts['executed_rewrites'] += bool(audit['changed'] and audit['executed'])
    return {'counts': dict(counts), 'claim': 'Observed explicit-contract coverage/corrections only; not general semantic error rate.'}
def paired(records, *, samples=1000, seed=42):
    if type(samples) is not int or samples < 2 or type(seed) is not int or seed < 0:
        raise ValueError('Bootstrap needs at least two samples and a nonnegative integer seed')
    groups, seen = defaultdict(list), set()
    divergences = Counter()
    for row in records:
        if row.get('format') != 'evocond_binding_factorial_v1' or not row.get('task_id'):
            raise ValueError('Expected identified factorial receipts')
        if type(row.get('seed')) is not int or row['seed'] < 0 or not isinstance(row.get('variant'), str):
            raise ValueError('Expected an explicit nonnegative seed and variant')
        key = (row['task_id'], row['variant'], row['seed'])
        if key in seen:
            raise ValueError('Repeated task/variant/seed receipt')
        seen.add(key)
        controls = row.get('controls', {})
        if set(controls) != {'policy_hash', 'prefix_hash', 'candidate_hash', 'environment_hash', 'budget_hash'} or any(
                not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in controls.values()):
            raise ValueError('Explicit shared control fingerprints are required')
        cells = row.get('cells', {})
        if set(cells) != set(CELLS):
            raise ValueError('All four paired cells are required; no dropping failed cells')
        for cell in cells.values():
            if cell.get('executed') is not True or type(cell.get('success')) is not bool or cell.get('controls') != controls:
                raise ValueError('All cells must declare real execution, final outcomes and matched controls')
            action = cell.get('first_action')
            if not isinstance(action, dict) or not isinstance(action.get('name'), str) or not isinstance(action.get('arguments'), dict):
                raise ValueError('First proposed action is required for divergence diagnostics')
        for left, right in (('semantic.reject', 'structural.reject'), ('semantic.rebind', 'structural.rebind')):
            a, b = cells[left]['first_action'], cells[right]['first_action']
            if a['name'] != b['name'] or a.get('tool_version') != b.get('tool_version'):
                kind = 'tool_or_version_differs'
            elif a['arguments'] != b['arguments']:
                kind = 'same_tool_arguments_differ'
            else:
                kind = 'identical_proposed_action'
            divergences[left+'__'+right+'.'+kind] += 1
        values = {k: int(cells[k]['success']) for k in CELLS}
        sr, sb, tr, tb = (values[k] for k in CELLS)
        groups[row['task_id']].append({'retrieval_at_reject': tr-sr, 'retrieval_at_rebind': tb-sb,
            'binding_at_semantic': sb-sr, 'binding_at_structural': tb-tr,
            'interaction': (tb-tr)-(sb-sr), **{'success.'+k: v for k, v in values.items()}})
    if not groups:
        raise ValueError('No paired data; cannot manufacture evidence')
    task_means = [{k: sum(r[k] for r in data)/len(data) for k in data[0]} for data in groups.values()]
    rng = random.Random(seed)
    boot = {k: [] for k in task_means[0]}
    for _ in range(samples):
        selected = [rng.choice(task_means) for _ in task_means]
        for k in boot:
            boot[k].append(sum(r[k] for r in selected)/len(selected))
    estimates = {k: {'mean': sum(r[k] for r in task_means)/len(task_means),
                     'cluster_bootstrap_interval': [sorted(v)[int(.025*(samples-1))], sorted(v)[int(.975*(samples-1))]]}
                 for k, v in boot.items()}
    return {'independent_tasks': len(groups), 'paired_receipts': len(seen), 'estimates': estimates,
            'first_action_comparisons': dict(divergences),
            'claim': 'Caller-recorded paired execution; cluster by base task. Not validated causal identification or a safety bound.'}
def read_object(path):
    return strict_json(path.read_text(encoding='utf-8-sig'), max_text=128_000_000)
def indexed(records, field):
    result = {}
    for row in records:
        key = row.get(field) if isinstance(row, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r'[a-f0-9]{64}', key) or key in result:
            raise ValueError('Expected one identified receipt per scheduled question')
        result[key] = row
    return result
def operand_attempt(folder, mode):
    protocol_path = folder/'protocol.json'
    protocol = operand_probe(read_object(protocol_path))
    complete = read_object(folder/'complete.json')
    if not isinstance(complete, dict) or protocol['mode'] != mode or file_digest(protocol_path) != complete.get('protocol_sha256'):
        raise ValueError('Operand attempt is incomplete or has a mismatched exposure mode')
    exports = relative(folder, complete['answers'])
    outcomes = folder/'runtime/outcomes.jsonl'
    if (file_digest(exports) != complete.get('answers_sha256')
            or file_digest(outcomes) != complete.get('outcomes_sha256')):
        raise ValueError('Operand attempt changed after completion')
    answers = indexed(rows(exports), 'question_sha256')
    episodes = indexed(rows(outcomes), 'task_id')
    if (type(complete.get('questions')) is not int or complete['questions'] < 1
            or answers.keys() != episodes.keys() or len(answers) != complete['questions']):
        raise ValueError('Operand attempt must cover its complete scheduled split')
    for row in episodes.values():
        usage = row.get('operand_usage', {})
        opportunities = row.get('operand_opportunities')
        if (row.get('format') != OUTCOME_FORMAT or row.get('split') != protocol['split']
                or row.get('operand_probe') != protocol or row.get('variant') not in BINDING_MODES
                or row.get('collection_branch') is not False or not isinstance(usage, dict)
                or set(usage) != {'offered', 'references', 'matched_hints'}
                or any(type(count) is not int or count < 0 for count in usage.values())
                or usage['matched_hints'] > usage['references']
                or (mode == 'withheld' and (usage['offered'] or usage['matched_hints']))
                or not isinstance(opportunities, dict) or set(opportunities)-{'confirmed', 'proposed'}):
            raise ValueError('Invalid operand exposure or execution receipt')
        for point in opportunities.values():
            if (not isinstance(point, dict) or set(point) != {'turn', 'prefix_sha256', 'candidates_sha256'}
                    or type(point['turn']) is not int or point['turn'] < 0
                    or any(not isinstance(point[key], str) or not re.fullmatch(r'[a-f0-9]{64}', point[key])
                           for key in ('prefix_sha256', 'candidates_sha256'))):
                raise ValueError('Invalid first eligible turn')
    return dict(protocol=protocol, complete=complete, answers=answers, episodes=episodes)
def source_pairs(task, trace):
    'Use pre-decision executions to propose unlabeled shared-input pairs.'
    if (not isinstance(trace, dict) or set(trace) != {'format', 'status', 'calls', 'consumers'}
            or trace['format'] != SOURCE_TRACE_FORMAT or trace['status'] not in ('observed', 'revised')
            or not isinstance(trace['calls'], list) or not isinstance(trace['consumers'], list)):
        raise ValueError('Missing trusted source trace; collect it with the frozen checkpoint')
    if trace['status'] == 'revised' and (trace['calls'] or trace['consumers']):
        raise ValueError('A revised question cannot supply a stable source trace')
    ledger, seen = trace['calls'], set()
    occurrences = Counter()
    producers = []
    for call in ledger:
        validate_record(call)
        if call['call_id'] in seen:
            raise ValueError('Duplicate invocation identity in source trace')
        seen.add(call['call_id'])
        version = call['tool_version']
        occurrences[version] += 1
        source = None
        if version is not None and call['success'] and call['result_available']:
            arguments = list(islice(_fields(call['arguments'], arrays=True), SOURCE_FIELD_LIMIT))
            outputs = [(path, value_hash, _pointer(call['result'], path)) for path, value_hash in
                islice(_fields(call['result'], arrays=True), SOURCE_FIELD_LIMIT)]
            source = dict(arguments=arguments, outputs=outputs, name=call['name'])
        producers.append((dict(tool_version=version, occurrence=occurrences[version]), source))
    found = {'distinct': [], 'equal': []}
    last = -1
    for target in trace['consumers']:
        if (not isinstance(target, dict) or set(target) != {'index', 'frontier'}
                or any(type(target[key]) is not int for key in target)
                or not 0 <= target['frontier'] <= target['index'] < len(ledger) or target['index'] <= last):
            raise ValueError('Invalid ordered consumer decision frontier')
        last = target['index']
        consumer = ledger[last]
        if not consumer['success'] or not consumer['result_available'] or consumer['tool_version'] is None:
            continue
        ready = [(key, source) for key, source in producers[:target['frontier']] if source is not None]
        prefix = canonical_hash([row['sha256'] for row in ledger[:target['frontier']]])
        for (left, a), (right, b) in combinations(ready, 2):
            shared = sorted((p, q, h) for p, h in a['arguments'] for q, k in b['arguments'] if h == k)
            if not shared:
                continue
            ordered = (left['tool_version'], left['occurrence']) < (right['tool_version'], right['occurrence'])
            shared_inputs = [dict(paths=[p, q] if ordered else [q, p], sha256=h) for p, q, h in shared]
            for field, observed in sorted(consumer['arguments'].items()):
                if type(observed) not in (str, int, float) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', field):
                    continue
                observed_hash = canonical_hash(observed)
                for (p, h, value), (q, k, other) in product(a['outputs'], b['outputs']):
                    if type(value) is not type(other) or observed_hash not in (h, k):
                        continue
                    kind = 'equal' if h == k else 'distinct'
                    if len(found[kind]) >= SOURCE_PAIR_LIMIT:
                        continue
                    sources = [
                        dict(name=a['name'], selector=dict(left, path=p), value=value),
                        dict(name=b['name'], selector=dict(right, path=q), value=other),
                    ]
                    # The packet gives neither producer the role of the observed operand.
                    sources.sort(key=lambda row: (row['selector']['tool_version'], row['selector']['occurrence']))
                    item = dict(task_id=task, kind=kind, consumer=dict(producers[last][0], argument=field),
                        consumer_name=consumer['name'], sources=sources, shared_inputs=shared_inputs,
                        decision_prefix_sha256=prefix)
                    other = {key: value for key, value in consumer['arguments'].items() if key != field}
                    found[kind].append(dict(item, candidate_sha256=canonical_hash(item),
                        other_arguments_sha256=canonical_hash(other)))
    return found
def mine_sources(folder):
    attempt = operand_attempt(folder, 'withheld')
    protocol, episodes, answers = (attempt[key] for key in ('protocol', 'episodes', 'answers'))
    if protocol.get('collect_source_traces') is not True:
        raise ValueError('This attempt has no trusted call ledger; collect source traces with the selected checkpoint')
    questions, candidates = {}, []
    coverage = Counter()
    for task, row in sorted(episodes.items()):
        trace = row.get('source_trace')
        pairs = source_pairs(task, trace)
        for kind, items in pairs.items():
            if items:
                coverage[kind+'_questions'] += 1
                candidates.extend(items)
        if any(pairs.values()):
            question = answers[task].get('question')
            if not isinstance(question, str) or question_hash(question) != task:
                raise ValueError('Source trace question differs from the frozen answer export')
            questions[task] = question
        else:
            coverage['revised_questions' if trace['status'] == 'revised' else 'no_pair_questions'] += 1
    return dict(format=SOURCE_CANDIDATES, controls=protocol, trace_sha256=attempt['complete']['outcomes_sha256'],
        scheduled=len(episodes), coverage=dict(coverage), questions=questions, candidates=candidates)
def seal_source_cases(packet, gold, truth, *, gold_hash, truth_hash):
    'Cross-check reviewer choices against an independently supplied task reference.'
    candidates = {row['candidate_sha256']: row for row in packet['candidates']}
    if not isinstance(truth, dict) or not gold['reviews']:
        raise ValueError('Provide independent question references and accepted case reviews')
    cases, selected = {}, {}
    for identity, review in gold['reviews'].items():
        option = candidates.get(identity)
        if option is None or option['kind'] != 'distinct':
            raise ValueError('Select a mined, distinct-value pair from this attempt')
        if (not isinstance(review, dict) or set(review) != {'correct_index', 'correct', 'decoy', 'shared_input', 'oracle'}
                or type(review['correct_index']) is not int or review['correct_index'] not in (0, 1)
                or not isinstance(review['shared_input'], dict) or set(review['shared_input']) != {'paths', 'truth'}
                or not isinstance(review['oracle'], dict) or set(review['oracle']) != {'path', 'truth'}):
            raise ValueError('Review must assign both sources, verify their shared input and specify the result check')
        task = option['task_id']
        reference = truth.get(task)
        if not isinstance(reference, dict) or task in cases:
            raise ValueError('Require one independently referenced pair per base question')
        correct = option['sources'][review['correct_index']]
        decoy = option['sources'][1-review['correct_index']]
        verified = {key: canonical_hash(_pointer(reference, review[key])) for key in SOURCE_ARMS}
        common = review['shared_input']
        verified['shared_input'] = canonical_hash(_pointer(reference, common['truth']))
        if (any(verified[key] != canonical_hash(row['value']) for key, row in zip(SOURCE_ARMS, (correct, decoy)))
                or dict(paths=common['paths'], sha256=verified['shared_input']) not in option['shared_inputs']):
            raise ValueError('Reviewed source values or shared input disagree with the independent reference')
        oracle = dict(path=review['oracle']['path'], equals=_pointer(reference, review['oracle']['truth']))
        index = review['correct_index']
        cases[task] = dict(consumer=option['consumer'], correct=correct['selector'], decoy=decoy['selector'],
            shared_input=dict(correct=common['paths'][index], decoy=common['paths'][1-index]),
            oracle=oracle, verified_values=verified, decision=dict(prefix_sha256=option['decision_prefix_sha256'],
                other_arguments_sha256=option['other_arguments_sha256']))
        selected[task] = identity
    preparation = {key: packet['controls'][key] for key in ('split', 'checkpoint_sha256', 'dataset_sha256')}
    preparation.update(trace_sha256=packet['trace_sha256'], gold_sha256=gold_hash,
        truth_sha256=truth_hash, selected=selected)
    return source_cases(dict(format=SOURCE_PROBE_FORMAT, cases=cases, preparation=preparation))
def prepare_sources(folder, gold_path):
    gold_hash = file_digest(gold_path)
    gold = read_object(gold_path)
    if (not isinstance(gold, dict) or set(gold) != {'format', 'authority', 'truth', 'reviews'}
            or gold['format'] != SOURCE_GOLD or not isinstance(gold['authority'], str)
            or not gold['authority'].strip() or not isinstance(gold['reviews'], dict)
            or not isinstance(gold['truth'], dict) or set(gold['truth']) != {'path', 'sha256'}):
        raise ValueError('Gold reviews need an identified authority and separate hashed reference file')
    truth_path = relative(gold_path.parent.resolve(), gold['truth']['path'])
    truth_hash = file_digest(truth_path)
    packet = mine_sources(folder)
    if (truth_path == gold_path.resolve() or truth_hash != gold['truth']['sha256']
            or truth_hash == packet['trace_sha256']):
        raise ValueError('Independent reference is missing or points to the observed rollout')
    truth = read_object(truth_path)
    manifest = seal_source_cases(packet, gold, truth, gold_hash=gold_hash, truth_hash=truth_hash)
    if file_digest(gold_path) != gold_hash or file_digest(truth_path) != truth_hash:
        raise ValueError('Gold review or reference changed while preparing the manifest')
    return manifest
def operand_scores(folder, attempts):
    protocol = read_object(folder/'judge_protocol.json')
    report = read_object(folder/'judge_report.json')
    modes = set(attempts)
    scope = attempts['withheld']['protocol']
    if (report.get('complete') is not True or digest(protocol) != report.get('protocol_sha256')
            or protocol.get('split') != scope['split'] or protocol.get('samples_per_question') != 1
            or protocol.get('dataset', {}).get('sha256') != scope['dataset_sha256']
            or set(protocol.get('arms', {})) != modes):
        raise ValueError('Offline judge must score the same split and all operand attempts')
    scores = {}
    for mode, attempt in attempts.items():
        recorded = protocol['arms'][mode]
        if recorded.get('sha256') != attempt['complete']['answers_sha256'] or recorded.get('missing_scored_zero') != 0:
            raise ValueError('Judge export does not match the completed operand attempt')
        by_question = indexed(read_object(folder/f'{mode}_scores.json'), 'question_sha256')
        answers = attempt['answers']
        if by_question.keys() != answers.keys() or any(
                row.get('sample_index') != 0 or row.get('output_sha256') != text_hash(answers[key]['output'])
                for key, row in by_question.items()):
            raise ValueError('Judge scores differ from the executed operand outputs')
        if sum(row['success'] is True for row in by_question.values()) != report['arms'][mode]['correct']:
            raise ValueError('Question scores disagree with the complete judge report')
        scores[mode] = by_question
    return scores
def operand_comparison(folders, judge=None):
    attempts = {mode: operand_attempt(folder, mode) for mode, folder in zip(OPERAND_PROBE_MODES, folders, strict=True)}
    base = attempts['withheld']
    shared = {key: value for key, value in base['protocol'].items() if key != 'mode'}
    questions = sorted(base['episodes'])
    for attempt in attempts.values():
        if (attempt['episodes'].keys() != base['episodes'].keys()
                or {key: value for key, value in attempt['protocol'].items() if key != 'mode'} != shared):
            raise ValueError('Operand attempts used different checkpoints, splits or environments')
        keys = ('actor', 'bank', 'snapshot', 'runtime_sha256', 'policy_step', 'variant')
        if any(any(key not in row or row[key] != base['episodes'][task].get(key) for key in keys)
               for task, row in attempt['episodes'].items()):
            raise ValueError('Operand attempts did not restore the same runtime state')
    scores = operand_scores(judge, attempts) if judge is not None else None
    result = dict(controls=shared, questions=len(questions), exposure={}, contrasts={})
    for mode, attempt in attempts.items():
        result['exposure'][mode] = {key: sum(row['operand_usage'][key] for row in attempt['episodes'].values())
            for key in ('offered', 'references', 'matched_hints')}
    for left, right, tier in (('withheld', 'confirmed', 'confirmed'), ('confirmed', 'deployed', 'proposed')):
        matched = []
        counts = dict.fromkeys(('matched_eligible', 'neither_eligible', 'opportunity_mismatch'), 0)
        for task in questions:
            a, b = (attempts[mode]['episodes'][task]['operand_opportunities'].get(tier) for mode in (left, right))
            if a is not None and a == b:
                matched.append(task)
                counts['matched_eligible'] += 1
            elif a is None and b is None:
                counts['neither_eligible'] += 1
            else:
                counts['opportunity_mismatch'] += 1
        row = dict(opportunities=counts, baseline=left, candidate=right)
        if scores is not None:
            subsets = {'all_questions': questions}
            if matched:
                subsets['matched_eligible_questions'] = matched
            for name, tasks in subsets.items():
                row[name] = paired_summary({label: [scores[mode][task] for task in tasks]
                    for label, mode in (('baseline', left), ('candidate', right))})
        result['contrasts'][right+'_vs_'+left] = row
    return result
def source_comparison(folder):
    attempt = operand_attempt(folder, 'withheld')
    protocol, episodes = attempt['protocol'], attempt['episodes']
    manifest = source_cases(read_object(folder/'sources.json'))
    cases = manifest['cases']
    if (canonical_hash(manifest) != protocol.get('source_cases_sha256')
            or set(cases) != {task for task, row in episodes.items() if 'source_substitution' in row}):
        raise ValueError('Source substitution receipts must cover exactly the frozen annotated cases')
    grouped = defaultdict(lambda: dict(status=Counter(), hint=Counter(), scored_hint=Counter(),
        scored_binding=Counter(), recency=Counter(), sensitive_hint=Counter(), invariant_hint=Counter(),
        scored=0, replay_calls=0))
    for task, case in cases.items():
        receipt = episodes[task]['source_substitution']
        status = receipt.get('status')
        if status not in (*SOURCE_UNSCORED, 'sensitive', 'invariant'):
            raise ValueError('Missing or invalid source substitution status')
        if status != 'consumer_not_reached' and (
                receipt['consumer'] != case['consumer']['tool_version'] or receipt['argument'] != case['consumer']['argument']):
            raise ValueError('Source substitution changed the annotated consumer or slot')
        hint = receipt.get('hint')
        if hint not in ('correct', 'decoy', 'other', 'absent', 'unavailable'):
            raise ValueError('Invalid source hint classification')
        group = grouped['unannotated' if case['shared_input'] is None else receipt['shared_input']]
        group['status'][status] += 1
        group['hint'][hint] += 1
        group['replay_calls'] += len(receipt.get('cells', {}))
        if status in ('sensitive', 'invariant'):
            cells = receipt.get('cells', {})
            natural = receipt.get('natural_source_value')
            if (set(cells) != set(SOURCE_ARMS) or natural not in SOURCE_ARMS
                    or any(cells[arm]['success'] is not True for arm in SOURCE_ARMS)
                    or cells['correct']['oracle'] is not True or cells['decoy']['oracle'] is not (status == 'invariant')
                    or cells[natural]['result_sha256'] != receipt['natural_result_sha256']
                    or cells['correct']['arguments_sha256'] == cells['decoy']['arguments_sha256']):
                raise ValueError('Scored source pair lacks an aligned control or distinct argument values')
            if 'decision' in case and case['decision'] != dict(prefix_sha256=receipt.get('decision_prefix_sha256'),
                    other_arguments_sha256=receipt.get('other_arguments_sha256')):
                raise ValueError('Scored source pair has drifted from the sealed decision')
            recency = receipt.get('recency', 'unavailable')
            if recency not in (*SOURCE_ARMS, 'unavailable') or ('decision' in case and recency == 'unavailable'):
                raise ValueError('Invalid same-prefix recency comparison')
            group['scored'] += 1
            group['scored_hint'][hint] += 1
            group['scored_binding'][receipt['observed_binding']] += 1
            group['recency'][recency] += 1
            group[status+'_hint'][hint] += 1
    return dict(format='evocond_source_comparison_v1', controls=protocol, scheduled=len(cases), groups=dict(grouped))
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('events', 'paired', 'operands', 'sources', 'mine', 'seal'))
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--confirmed', type=Path)
    parser.add_argument('--deployed', type=Path)
    parser.add_argument('--judge', type=Path)
    parser.add_argument('--gold', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    if (args.gold is not None) != (args.kind == 'seal'):
        parser.error('Pass --gold only when sealing a reviewed source manifest')
    if args.kind == 'operands':
        if args.confirmed is None or args.deployed is None:
            parser.error('Pass all three completed attempts with --input, --confirmed and --deployed')
        report = operand_comparison((args.input, args.confirmed, args.deployed), args.judge)
    else:
        if args.confirmed is not None or args.deployed is not None or args.judge is not None:
            parser.error('Operand attempt and judge paths require the operands command')
        if args.kind == 'sources':
            report = source_comparison(args.input)
        elif args.kind == 'mine':
            report = mine_sources(args.input)
        elif args.kind == 'seal':
            report = prepare_sources(args.input, args.gold)
        else:
            report = (events if args.kind == 'events' else paired)(rows(args.input))
    if args.run:
        if args.output is None:
            parser.error('--run requires a new output file')
        publish(args.output, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if args.kind == 'mine':
        report = dict(scheduled=report['scheduled'], coverage=report['coverage'], candidates=len(report['candidates']))
    elif args.kind == 'seal':
        report = dict(cases=len(report['cases']), split=report['preparation']['split'])
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
