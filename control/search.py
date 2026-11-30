# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Record document search and score fixed-prefix search probes.'
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import string
import unicodedata
from urllib.parse import urlsplit
from control.contracts import strict_json
from control.isolation import canonical_hash

FORMAT = 'evocond_search_probe_v1'
INTERVENTION = 'adjacent_relation_swap_one_decision_v2'
CELLS = ('old_semantic', 'old_structural', 'new_semantic', 'new_structural', 'old_repeat')
ADOPTION = 'evocond_search_adoption_v1'
ADOPTION_SCOPE = ('checkpoint', 'bank', 'source_sha256', 'environment_sha256', 'corpus_revision', 'index_revision', 'budget')
NEW_CELLS = ('new_semantic', 'new_structural')
HEADING = 'Following are the search results given by the wiki search engine:'
EMPTY = 'No relevant documents found'
MAX_BYTES = 1048576

class SearchResponseError(ValueError):
    pass

def digest(text):
    return sha256(text.encode('utf-8')).hexdigest()

def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None

def revision(path):
    hasher = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def render(text):
    title, _, body = text.partition('\n')
    return '\nsearch results: "'+title.strip('"')+'"\n'+body

def endpoint(value):
    if not isinstance(value, str):
        raise ValueError('Declare the HTTP(S) /retrieve endpoint')
    parsed = urlsplit(value)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.path != '/retrieve'
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Declare the HTTP(S) /retrieve endpoint')
    return value

def session():
    import requests
    from requests.adapters import HTTPAdapter
    client = requests.Session()
    client.trust_env = False
    for scheme in ('http://', 'https://'):
        client.mount(scheme, HTTPAdapter(pool_connections=32, pool_maxsize=32))
    return client

def fetch(client, url, query, topk):
    validate(dict(query=query, topk=topk, hits=[]))
    with client.post(endpoint(url), json=dict(queries=[query], topk=topk, return_scores=True),
                     timeout=(5, 10), stream=True, allow_redirects=False) as reply:
        if reply.status_code != 200:
            raise SearchResponseError(f'retrieval HTTP status {reply.status_code}')
        data = bytearray()
        for chunk in reply.iter_content(16384):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise SearchResponseError('response exceeded size limit')
    return response(query, topk, json.loads(data))

def response(query, topk, data):
    batches = data.get('result') if isinstance(data, dict) else None
    if batches == []:
        batches = [[]]
    if not isinstance(batches, list) or len(batches) != 1 or not isinstance(batches[0], list):
        raise ValueError('Search needs exactly one ranked result list')
    hits = []
    for rank, item in enumerate(batches[0], 1):
        text = item['document']['contents']
        if not isinstance(text, str):
            raise ValueError('Document contents must be text')
        hits.append(dict(passage_id=digest(text), rank=rank, reference=render(text)))
    visible = hits[:topk]
    output = HEADING+''.join(hit['reference'] for hit in visible) if visible else EMPTY
    return output, dict(query=query, topk=topk, corpus_revision=data.get('corpus_revision'),
        index_revision=data.get('index_revision'), hits=hits)

def validate(record, *, identified=False):
    if (not isinstance(record, dict) or not isinstance(record.get('query'), str) or not record['query'].strip()
            or len(record['query']) > 16000 or type(record.get('topk')) is not int or not 1 <= record['topk'] <= 10
            or not isinstance(record.get('hits'), list)):
        raise ValueError('Invalid document search receipt')
    for key in ('corpus_revision', 'index_revision'):
        if (identified or record.get(key) is not None) and not is_hash(record.get(key)):
            raise ValueError('Search evidence requires pinned corpus and index hashes')
    for rank, hit in enumerate(record['hits'], 1):
        if (not isinstance(hit, dict) or not is_hash(hit.get('passage_id')) or type(hit.get('rank')) is not int
                or hit['rank'] != rank or not isinstance(hit.get('reference'), str) or not hit['reference']):
            raise ValueError('Search evidence requires ordered passage references')
    return record

def observe(context, record, *, prefix=False):
    validate(record, identified='search_probe' in context)
    row = deepcopy(record)
    for key in ('corpus_revision', 'index_revision'):
        if 'search_probe' in context and row[key] != context['search_probe'][key]:
            raise ValueError('Search service snapshot differs from the shared prefix')
    row.update(turn=context['assistant_turn'], prefix=prefix, visible=[], first_seen=[])
    context.setdefault('document_searches', []).append(row)

def delivered(context, rendered):
    records = context.get('document_searches', [])
    seen = {value for row in records for value in row['visible']}
    cursor = 0
    for row in records:
        if row['turn'] != context['assistant_turn'] or row.get('delivery_checked'):
            continue
        hits = row['hits'][:row['topk']]
        if 'search_probe' in context:
            # Strict replay delivers whole tool replies, including binding corrections.
            body = prefix_text(row)
            wrapped = '"tool_response": '+json.dumps(body, ensure_ascii=False)
            matches = [(pos, len(text)) for text in (body, wrapped) if (pos := rendered.find(text, cursor)) >= 0]
            if not matches:
                raise ValueError('Search reply is missing from the delivered probe observation')
            position, length = min(matches)
            cursor = position+length
        for hit in hits:
            if 'search_probe' not in context:
                index = rendered.find(hit['reference'], cursor)
                if index < 0:
                    continue
                cursor = index+len(hit['reference'])
            key = hit['passage_id']
            row['visible'].append(key)
            if key not in seen:
                row['first_seen'].append(key)
                seen.add(key)
        row['delivery_checked'] = True

def evidence(context):
    return [{**{key: value for key, value in row.items() if key != 'hits'},
        'returned': [hit['passage_id'] for hit in row['hits']]} for row in context.get('document_searches', [])]

def repetitions(events):
    queries = [' '.join(row['query'].casefold().split()) for row in events]
    return len(queries)-len(set(queries))

def adjacent(ranking):
    # Only direct, positively supported precedence can reverse adjacent tools.
    weights = {(edge['source'], edge['target']): edge['weight'] for row in ranking for edge in row['edges']
               if edge['source'] == row['canonical'] and edge['mass'] > 0 and not edge['cold_start_blind']}
    ordered = list(ranking)
    best, margin = None, 0.0
    for index, (left, right) in enumerate(zip(ranking, ranking[1:])):
        a, b = left['canonical'], right['canonical']
        gain = weights.get((b, a), 0.0) - max(0.0, weights.get((a, b), 0.0))
        if gain > margin:
            best, margin = index, gain
    if best is None:
        return ordered, []
    pair = [row['version'] for row in ordered[best:best+2]]
    ordered[best:best+2] = reversed(ordered[best:best+2])
    return ordered, pair

def prompt_history(blocks, semantic_prefix):
    # Preserve the observed rollout; change only the initial list in later inputs.
    if len(blocks) < 3 or len(blocks) % 2 != 1 or not semantic_prefix:
        raise ValueError('Expected a search observation after the fixed prompt and plan')
    prefix = blocks[2] if len(blocks) == 3 else semantic_prefix
    return [*blocks[:2], prefix, *blocks[3:]]

def manifest(value):
    fields = {'format', 'budget', 'endpoint', 'corpus_revision', 'index_revision', 'prefixes', 'checkpoints'}
    if (not isinstance(value, dict) or value.keys() != fields or value.get('format') != FORMAT
            or type(value.get('budget')) is not int or not 1 <= value['budget'] <= 32
            or not isinstance(value.get('prefixes'), dict) or not value['prefixes']):
        raise ValueError('Declare a fixed-prefix search study and a positive call budget')
    for key in ('corpus_revision', 'index_revision'):
        if not is_hash(value.get(key)):
            raise ValueError('Declare a SHA256 for each retrieval artifact')
    endpoint(value.get('endpoint'))
    paths = value.get('checkpoints')
    if not isinstance(paths, dict) or paths.keys() != {'old', 'new', 'bank'} or any(
            not isinstance(path, str) or not path for path in paths.values()):
        raise ValueError('Declare old, new and bank checkpoint paths')
    for task, prefix in value['prefixes'].items():
        if (not is_hash(task) or not isinstance(prefix, dict) or set(prefix) != {'plan', 'search'}
                or not isinstance(prefix['plan'], str) or not prefix['plan'].strip()):
            raise ValueError('Each question hash needs a fixed plan and first search')
        search = validate(prefix['search'], identified=True)
        if any(search[key] != value[key] for key in ('corpus_revision', 'index_revision')):
            raise ValueError('Prefix retrieval revision mismatch')
    return value

def prepare(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get('prefixes'), dict):
        raise ValueError('Declare format, budget, endpoint, revisions, prefixes and checkpoint paths')
    rows = {}
    for task, row in spec['prefixes'].items():
        if not isinstance(row, dict) or set(row) - {'plan', 'query', 'topk'} or not is_hash(task):
            raise ValueError('Each question hash needs a fixed plan and first-hop query')
        rows[task] = dict(plan=row.get('plan'), search=dict(query=row.get('query'), topk=row.get('topk', 3),
            hits=[], corpus_revision=spec.get('corpus_revision'), index_revision=spec.get('index_revision')))
    manifest(dict(spec, prefixes=rows))
    with session() as client:
        for row in rows.values():
            original = row['search']
            _, receipt = fetch(client, spec['endpoint'], original['query'], original['topk'])
            if any(receipt[k] != spec[k] for k in ('corpus_revision', 'index_revision')):
                raise ValueError('The search sidecar lacks the declared corpus and index revisions')
            row['search'] = receipt
    return manifest(dict(spec, prefixes=rows))

def prefix_text(record):
    hits = record['hits'][:record['topk']]
    return HEADING+''.join(hit['reference'] for hit in hits) if hits else EMPTY

def coverage(path, expected, facts, prefixes=None):
    remaining = {key for rows in facts.values() for group in rows for key in group}
    references = {}
    for prefix in (prefixes or {}).values():
        for hit in prefix['search']['hits']:
            if references.setdefault(hit['passage_id'], hit['reference']) != hit['reference']:
                raise ValueError('Conflicting first-hop text for the same passage')
    hasher = sha256()
    with Path(path).open('rb') as stream:
        for line in stream:
            hasher.update(line)
            if (remaining or references) and line.strip():
                text = json.loads(line)['contents']
                key = digest(text)
                remaining.discard(key)
                if key in references and references.pop(key) != render(text):
                    raise ValueError('First-hop passage text differs from the pinned corpus')
    if hasher.hexdigest() != expected:
        raise ValueError('Coverage corpus differs from the frozen retrieval corpus')
    if references:
        raise ValueError('First-hop passages are missing from the pinned corpus')
    return {task: [sorted(set(group)-remaining) for group in rows] for task, rows in facts.items()}

def hotpot(spec, dataset, corpus):
    from control.runtime import task_identity
    spec = manifest(spec)
    if not isinstance(dataset, list):
        raise ValueError('HotpotQA annotations must be an array of original examples')
    def flatten(value):
        return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
    indexed, annotations = {}, {}
    for row in dataset:
        task = task_identity(row['question'])
        if task not in spec['prefixes']:
            continue
        if task in annotations:
            raise ValueError('HotpotQA contains repeated questions in the selected panel')
        context = dict(row['context'])
        groups = []
        for title, index in row['supporting_facts']:
            sentences = context.get(title)
            if not isinstance(sentences, list) or type(index) is not int or not 0 <= index < len(sentences):
                raise ValueError('HotpotQA supporting fact is outside the original context')
            sentence = flatten(sentences[index])
            if not sentence:
                raise ValueError('HotpotQA supporting fact has no text')
            aliases = []
            groups.append(aliases)
            indexed.setdefault(flatten(title), []).append((sentence, aliases))
        if not groups or not isinstance(row['answer'], str) or not normalize(row['answer']):
            raise ValueError('HotpotQA example has no supporting facts or answer')
        annotations[task] = dict(answers=[row['answer']], facts=groups)
    if annotations.keys() != spec['prefixes'].keys():
        raise ValueError('HotpotQA annotations do not cover all requested questions')
    hasher = sha256()
    with Path(corpus).open('rb') as stream:
        for line in stream:
            hasher.update(line)
            if not line.strip():
                continue
            text = json.loads(line)['contents']
            title, _, body = text.partition('\n')
            if matches := indexed.get(flatten(title.strip('"'))):
                normalized = ' '+flatten(body)+' '
                key = digest(text)
                for sentence, aliases in matches:
                    if ' '+sentence+' ' in normalized and key not in aliases:
                        aliases.append(key)
    if hasher.hexdigest() != spec['corpus_revision']:
        raise ValueError('Annotation corpus differs from the frozen retrieval corpus')
    return annotations

def normalize(answer):
    text = answer.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

def answer_scores(output, answers):
    matches = re.findall(r'<answer>\s*(.*?)\s*</answer>', output, flags=re.S)
    raw = matches[-1].strip() if matches else ''
    boxed = re.fullmatch(r'\\boxed\{(.*)\}', raw, flags=re.S)
    answer = normalize(boxed[1] if boxed else raw)
    exact, f1 = 0, 0.
    for target in map(normalize, answers):
        exact = max(exact, int(answer == target))
        if answer != target and {answer, target} & {'yes', 'no', 'noanswer'}:
            continue
        overlap = sum((Counter(answer.split()) & Counter(target.split())).values())
        if overlap:
            f1 = max(f1, 2*overlap/(len(answer.split())+len(target.split())))
    return exact, f1

def interval(values, seed):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values)))/len(values) for _ in range(1000))
    return dict(mean=sum(values)/len(values), interval=[means[25], means[974]])

def load_exports(spec, exports):
    by_cell, deployments, banks = {}, set(), set()
    actors = {}
    protocol = canonical_hash(spec)
    for cell, path in exports.items():
        rows = {}
        with Path(path).open(encoding='utf-8') as stream:
            for line in stream:
                row = strict_json(line, max_text=16*1024*1024)
                task = row['question_sha256']
                if task in rows or task not in spec['prefixes']:
                    raise ValueError('Duplicate or unexpected probe question')
                probe = row['search_probe']
                if probe.get('intervention') != INTERVENTION:
                    raise ValueError('Regenerate this cell with the single-decision adjacent swap protocol')
                if (probe['cell'] != cell or not is_hash(probe['checkpoint']) or not is_hash(probe['bank'])
                        or probe['split'] != 'validation' or probe['task'] != task
                        or probe['protocol_sha256'] != protocol
                        or not all(is_hash(probe.get(k)) for k in ('source_sha256', 'environment_sha256', 'prefix_sha256'))
                        or type(probe['budget']) is not int or probe['budget'] != spec['budget'] or any(probe[k] != spec[k]
                            for k in ('corpus_revision', 'index_revision'))):
                    raise ValueError('Search study receipt differs from its cell protocol')
                check_searches(spec, task, row['document_searches'], row['actor_decisions'])
                deployments.add((probe['source_sha256'], probe['environment_sha256']))
                banks.add(probe['bank'])
                actors.setdefault(cell.split('_')[0], set()).add(probe['checkpoint'])
                rows[task] = row
        if rows.keys() != spec['prefixes'].keys():
            raise ValueError('Every probe cell must account for every scheduled question')
        by_cell[cell] = rows
    if len(deployments) != 1 or len(banks) != 1 or any(len(items) != 1 for items in actors.values()):
        raise ValueError('Probe cells must share an evaluation source, environment and bank and use one checkpoint per age')
    if len(actors) == 2 and actors['old'] == actors['new']:
        raise ValueError('Require two distinct actor checkpoints')
    return by_cell

def check_repeat(by_cell):
    for task, original in by_cell['old_semantic'].items():
        repeat = by_cell['old_repeat'][task]
        if (original['search_probe']['prefix_sha256'] != repeat['search_probe']['prefix_sha256']
                or any(original[key] != repeat[key] for key in ('document_searches', 'tool_list_selections', 'output'))):
            raise ValueError('Same-prefix same-list repeat changed the search trajectory or answer')
        for cell, row in (('old_semantic', original), ('old_repeat', repeat)):
            check_presentations(cell, row['tool_list_selections'], row.get('actor_decisions'))
    return dict(replay_passed=True, questions=len(by_cell['old_semantic']))

def check_presentations(cell, selections, decisions):
    if (type(decisions) is not int or decisions < 1 or not isinstance(selections, list)
            or len(selections) not in (decisions, decisions+1)):
        raise ValueError('Each actor decision needs a delivered tool presentation')
    default_prefix = None
    for index, item in enumerate(selections):
        semantic, pair = item['semantic_versions'], item['proposed_pair']
        if (type(item.get('turn')) is not int or item['turn'] != index+1
                or not isinstance(semantic, list) or len(set(semantic)) != len(semantic) or not isinstance(pair, list)
                or not all(is_hash(item.get(key)) for key in ('payload_hash', 'semantic_payload_hash', 'candidate_hash'))):
            raise ValueError('A probe presentation requires unique tools and identified payloads')
        expected = list(semantic)
        if pair:
            if index or len(pair) != 2 or pair[0] not in semantic:
                raise ValueError('Only the initial tool list can propose a pair')
            pos = semantic.index(pair[0])
            if semantic[pos:pos+2] != pair:
                raise ValueError('The proposed tool versions must be adjacent in semantic order')
            if cell.endswith('_structural'):
                expected[pos:pos+2] = reversed(pair)
        swapped = expected != semantic
        if item['versions'] != expected or (item['payload_hash'] != item['semantic_payload_hash']) != swapped:
            raise ValueError('The presented payload differs from the assigned adjacent swap')
        history = item.get('history')
        if index == decisions and history is None and 'visible_prompt_sha256' not in item:
            continue
        if (index >= decisions or not isinstance(history, dict) or not is_hash(item.get('visible_prompt_sha256'))
                or not all(is_hash(history.get(key)) for key in ('prefix_tokens', 'semantic_prefix_tokens', 'prompt_tokens'))):
            raise ValueError('Missing or unexpected actor prompt receipt')
        if index == 0:
            default_prefix = history['semantic_prefix_tokens']
        if history.get('actor_prompt_sha256') != history['prompt_tokens']:
            raise ValueError('The inference engine did not acknowledge the recorded actor prompt')
        if (history['semantic_prefix_tokens'] != default_prefix or
                (history['prefix_tokens'] != default_prefix) != swapped):
            raise ValueError('The model-visible prefix must return to semantic order after one decision')
    return default_prefix

def check_searches(spec, task, events, decisions):
    if (type(decisions) is not int or decisions < 1 or not isinstance(events, list)
            or not 1 <= len(events) <= spec['budget']):
        raise ValueError('Probe search trace exceeds its frozen budget or lacks the first hop')
    first = spec['prefixes'][task]['search']
    returned = [hit['passage_id'] for hit in first['hits']]
    previous = 1
    for index, event in enumerate(events):
        turn = event['turn']
        if (type(turn) is not int or not previous <= turn <= decisions+1
                or (turn == 1) != (index == 0) or event['prefix'] is not (index == 0)
                or event.get('delivery_checked', False) is not (turn <= decisions)
                or any(event.get(key) != spec[key] for key in ('corpus_revision', 'index_revision'))):
            raise ValueError('Search receipt differs from the frozen prefix, actor turn or retrieval snapshot')
        previous = turn
    event = events[0]
    if (event['query'] != first['query'] or type(event['topk']) is not int or event['topk'] != first['topk']
            or event['returned'] != returned or event['visible'] != returned[:first['topk']]):
        raise ValueError('Executed first-hop evidence differs from the study manifest')

def completion(events, groups, budget):
    if not groups or not 1 <= len(events) <= budget:
        raise ValueError('Evidence completion requires supporting facts and a bounded search trace')
    seen, first = set(), None
    previous_turn = -1
    for call, event in enumerate(events, 1):
        turn = event['turn']
        if type(turn) is not int or turn < previous_turn:
            raise ValueError('Search receipts must follow actor turn order')
        previous_turn = turn
        visible = event['visible']
        if (type(event['topk']) is not int or not 1 <= event['topk'] <= 10
                or not isinstance(event['returned'], list) or not isinstance(visible, list)):
            raise ValueError('Search evidence requires ranked return and visibility lists')
        ranked = iter(event['returned'][:event['topk']])
        if ((visible and not event.get('delivery_checked')) or not all(key in ranked for key in visible)
                or event['first_seen'] != list(dict.fromkeys(key for key in visible if key not in seen))):
            raise ValueError('Visible evidence must come from delivered search results')
        seen.update(visible)
        # One reply delivers every search from the same assistant turn together.
        delivered_turn = call == len(events) or events[call]['turn'] != turn
        if first is None and delivered_turn and all(seen.intersection(group) for group in groups):
            first = call
    return first, [int(first is not None and first <= call) for call in range(1, budget+1)]

def matched(spec, annotations, corpus, exports):
    spec = manifest(spec)
    if set(annotations) != set(spec['prefixes']):
        raise ValueError('Require annotations for every probe question')
    by_cell = load_exports(spec, exports)
    if 'old_repeat' in by_cell:
        check_repeat(by_cell)
    facts = {}
    for task, row in annotations.items():
        groups, answers = row.get('facts'), row.get('answers')
        if (not isinstance(groups, list) or not groups or any(not isinstance(g, list) or any(not is_hash(v) for v in g) for g in groups)
                or not isinstance(answers, list) or not answers or any(not isinstance(a, str) or not normalize(a) for a in answers)):
            raise ValueError('Annotations require passage aliases per supporting fact and nonempty answers')
        facts[task] = groups
    covered = coverage(corpus, spec['corpus_revision'], facts, spec['prefixes'])
    paired = []
    for task in sorted(facts):
        scores = {}
        controls = []
        for cell in by_cell:
            row = by_cell[cell][task]
            probe, events = row['search_probe'], row['document_searches']
            selections = row['tool_list_selections']
            default_prefix = check_presentations(cell, selections, row.get('actor_decisions'))
            selection = selections[0]
            controls.append((probe['prefix_sha256'], selection['semantic_payload_hash'], selection['candidate_hash'],
                selection['semantic_versions'], selection['proposed_pair'], default_prefix))
            first_call, curve = completion(events, covered[task], spec['budget'])
            em, f1 = answer_scores(row['output'], annotations[task]['answers'])
            scores[cell] = dict(curve=curve, first_complete_call=first_call, em=em, f1=f1, calls=len(events), repeated=repetitions(events),
                cost=row.get('accounted_cost'), payload_hash=selection['payload_hash'],
                input_tokens=row['actor_input_tokens'], output_tokens=row['actor_output_tokens'],
                initial_versions=selection['versions'], initial_prompt_sha256=selection['history']['prompt_tokens'])
        if any(control != controls[0] for control in controls[1:]):
            raise ValueError('A cell changed the prefix, candidate pool or pinned tool set')
        for age in ('old', 'new'):
            if age+'_semantic' not in scores:
                continue
            semantic, structural = scores[age+'_semantic'], scores[age+'_structural']
            changed = semantic['initial_versions'] != structural['initial_versions']
            same_input = semantic['initial_prompt_sha256'] == structural['initial_prompt_sha256']
            if changed == same_input:
                raise ValueError('The observed initial prompts disagree with the tool-order assignment')
        if 'old_semantic' in scores:
            for mode in ('semantic', 'structural'):
                if scores['old_'+mode]['initial_prompt_sha256'] != scores['new_'+mode]['initial_prompt_sha256']:
                    raise ValueError('Both checkpoints must receive identical initial tokens for the assigned order')
        paired.append(dict(task=task, covered=all(covered[task]), scores=scores))
    probe = next(iter(by_cell['new_semantic'].values()))['search_probe']
    return paired, {key: probe[key] for key in ADOPTION_SCOPE}

def transition(semantic, structural, budget):
    # Censor incomplete evidence one call beyond the common budget.
    gain = (semantic if semantic is not None else budget+1)-(structural if structural is not None else budget+1)
    if semantic is None:
        return ('rescue' if structural is not None else 'both_incomplete'), gain
    if structural is None:
        return 'displacement', gain
    return ('acceleration' if gain > 0 else 'delay' if gain < 0 else 'same_completion'), gain

def adoption_statistics(pairs, budget):
    outcomes = [transition(*times, budget) for times in pairs.values() if times is not None]
    wins = sum(gain > 0 for _, gain in outcomes)
    losses = sum(gain < 0 for _, gain in outcomes)
    gain = sum(value for _, value in outcomes)
    displacements = sum(kind == 'displacement' for kind, _ in outcomes)
    # Exact one-sided sign test conditional on the number of non-ties.
    non_ties = wins+losses
    mass = tail = 1
    for count in range(non_ties, wins, -1):
        mass = mass*count//(non_ties-count+1)
        tail += mass
    probability = tail/(1 << non_ties)
    approved = probability <= .05 and gain > 0 and displacements == 0
    return dict(covered=len(outcomes), wins=wins, losses=losses, displacements=displacements, sign_p=probability,
        mean_capped_call_gain=gain/len(outcomes) if outcomes else None,
        selected_cell='new_structural' if approved else 'new_semantic')

def calibrate(spec, annotations, corpus, exports):
    if set(exports) != set(NEW_CELLS):
        raise ValueError('Adoption calibration requires both new-checkpoint branches')
    paired, scope = matched(spec, annotations, corpus, exports)
    for row in paired:
        semantic, structural = (row['scores'][cell] for cell in NEW_CELLS)
        if (semantic['initial_prompt_sha256'] == structural['initial_prompt_sha256']
                and semantic['first_complete_call'] != structural['first_complete_call']):
            raise ValueError('Identical inputs produced different evidence times during calibration')
    pairs = {row['task']: [row['scores'][key]['first_complete_call'] for key in NEW_CELLS]
        if row['covered'] else None for row in paired}
    return dict(format=ADOPTION, intervention=INTERVENTION, scope=scope, protocol_sha256=canonical_hash(spec),
        pairs=pairs, statistics=adoption_statistics(pairs, spec['budget']))

def adopt(receipt, tasks, scope):
    if (not isinstance(receipt, dict) or receipt.get('format') != ADOPTION or receipt.get('intervention') != INTERVENTION
            or not is_hash(receipt.get('protocol_sha256'))):
        raise ValueError('Invalid search adoption calibration')
    basis, pairs = receipt.get('scope'), receipt.get('pairs')
    if (not isinstance(basis, dict) or set(basis) != set(ADOPTION_SCOPE) or type(basis.get('budget')) is not int
            or not 1 <= basis['budget'] <= 32 or any(not is_hash(basis[key]) for key in ADOPTION_SCOPE if key != 'budget')
            or any(basis.get(key) != value for key, value in scope.items())):
        raise ValueError('Search adoption calibration belongs to a different checkpoint or execution basis')
    if not isinstance(pairs, dict) or not pairs or any(not is_hash(key) for key in pairs):
        raise ValueError('Search adoption requires identified calibration questions')
    if set(tasks).intersection(pairs):
        raise ValueError('Search adoption and evaluation questions must be disjoint')
    budget = basis['budget']
    if any(times is not None and (not isinstance(times, list) or len(times) != 2
            or any(value is not None and (type(value) is not int or not 1 <= value <= budget) for value in times))
            for times in pairs.values()):
        raise ValueError('Invalid paired calibration completion times')
    statistics = adoption_statistics(pairs, budget)
    if statistics != receipt.get('statistics'):
        raise ValueError('Search adoption decision does not match its calibration pairs')
    return statistics['selected_cell']

def panel(spec, annotations, corpus, exports, adoption=None):
    if set(exports) != set(CELLS):
        raise ValueError('Require four search cells plus the repeat control')
    paired, scope = matched(spec, annotations, corpus, exports)
    selected = adopt(adoption, spec['prefixes'], scope) if adoption is not None else None
    eligible = [row['scores'] for row in paired if row['covered']]
    for scores in eligible:
        for age in ('old', 'new'):
            times = [scores[age+'_'+mode]['first_complete_call'] for mode in ('semantic', 'structural')]
            kind, gain = transition(*times, spec['budget'])
            scores[age+'_structural'].update(evidence_transition=kind, capped_call_gain=gain)
    curves = {}
    for index in range(spec['budget']):
        cells = {cell: [row[cell]['curve'][index] for row in eligible] for cell in CELLS}
        old = [b-a for a,b in zip(cells['old_semantic'], cells['old_structural'])]
        new = [b-a for a,b in zip(cells['new_semantic'], cells['new_structural'])]
        curves[index+1] = None if not eligible else dict(
            complete={cell: interval(values, index) for cell, values in cells.items()},
            old_gain=interval(old, index), new_gain=interval(new, index),
            gain_change=interval([b-a for a,b in zip(old,new)], index),
            replaced=sum(a == 1 and b == 0 and s == 1 for a,b,s in zip(old,new,cells['new_semantic'])),
            replaced_with_extra_searches=sum(a == 1 and b == 0 and s == 1 and
                row['new_structural']['first_complete_call'] > row['new_semantic']['first_complete_call']
                for a,b,s,row in zip(old,new,cells['new_semantic'],eligible)),
            harmed=sum(a == -1 for a in new),
            harm_after_old_help=sum(a == 1 and b == -1 for a,b in zip(old,new)))
    summary = {}
    for cell in CELLS:
        rows = [row['scores'][cell] for row in paired]
        summary[cell] = {key: sum(row[key] for row in rows)/len(rows)
            for key in ('em', 'f1', 'calls', 'input_tokens', 'output_tokens')}
        summary[cell]['repeat_search_rate'] = sum(row['repeated'] for row in rows)/sum(row['calls'] for row in rows)
        completed = [r[cell]['first_complete_call'] for r in eligible if r[cell]['first_complete_call'] is not None]
        summary[cell]['evidence_completion'] = dict(covered=len(eligible), completed=len(completed),
            incomplete=len(eligible)-len(completed), mean_calls_when_complete=sum(completed)/len(completed) if completed else None)
        summary[cell]['accounted_cost'] = None if any(row['cost'] is None for row in rows) else sum(row['cost'] for row in rows)/len(rows)
    changed = {age: sum(row['scores'][age+'_semantic']['initial_versions'] != row['scores'][age+'_structural']['initial_versions']
        for row in paired) for age in ('old', 'new')}
    effects = {}
    for age in ('old', 'new'):
        effects[age] = dict(transitions=dict(Counter(row[age+'_structural']['evidence_transition'] for row in eligible)),
            capped_call_gain=interval([row[age+'_structural']['capped_call_gain'] for row in eligible], 0) if eligible else None)
    transfer = Counter()
    for scores in eligible:
        if scores['old_structural']['capped_call_gain'] <= 0:
            continue
        current = scores['new_structural']
        old_time = scores['old_structural']['first_complete_call']
        semantic_time = scores['new_semantic']['first_complete_call']
        kind = current['evidence_transition']
        transfer[kind] += 1
        if kind in ('same_completion', 'delay') and semantic_time <= old_time:
            transfer['replaced'] += 1
    changes = [row['new_structural']['capped_call_gain']-row['old_structural']['capped_call_gain'] for row in eligible]
    result = dict(intervention=INTERVENTION, questions=len(paired), corpus_covered=len(eligible), initial_order_changed=changed,
        curves=curves, summary=summary, paired=paired, timing_effects=effects,
        timing_effect_change=interval(changes, 0) if changes else None, transitions_after_old_gain=dict(transfer))
    if selected:
        # Both possible actions were executed on every evaluation question.
        default_counts = summary['new_semantic']['evidence_completion']
        unchanged = dict(transitions=dict(same_completion=default_counts['completed'],
            both_incomplete=default_counts['incomplete']), capped_call_gain=dict(mean=0., interval=[0., 0.]) if eligible else None)
        result['calibrated_policy'] = dict(selected_cell=selected, calibration_sha256=canonical_hash(adoption),
            summary=summary[selected], timing_effects=effects['new'] if selected == 'new_structural' else unchanged)
    return result

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
