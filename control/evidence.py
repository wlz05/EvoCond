# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Explicit, episode-local dataflow receipts, never value-equality guesswork.'
from __future__ import annotations
from copy import deepcopy
import re
from control.isolation import ModelToolInputError, canonical_hash, finite_inputs, function_schema, validate_arguments
from control.contracts import _schema_check
FORMAT = "searl_explicit_dataflow_v1"
BINDINGS = 'evocond_operand_memory_v3'
CONTRAST_BINDINGS = 'evocond_operand_memory_v4'
LEGACY_BINDINGS = 'evocond_operand_memory_v1'
EXPOSED_BINDINGS = 'evocond_operand_memory_v2'
REFERENCE = "__searl_result_ref__"
IDENTITY = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
VERSION = re.compile(r"[0-9a-f]{64}\Z")
REFERENCE_NOTE = ('To pass an earlier result into a tool argument, use '
                  '{"__searl_result_ref__":{"call_id":"the returned call_id","path":"/field"}}. '
                  'The path is a JSON Pointer into execution_result; use "" for the whole result. '
                  'Only successful calls from this episode may be referenced.')
def _json(value):
    finite_inputs({"value": value})
    return deepcopy(value)
def _escape(value):
    return str(value).replace("~", "~0").replace("/", "~1")
def _pointer(value, path):
    if not isinstance(path, str) or len(path) > 1024 or (path and not path.startswith("/")):
        raise ModelToolInputError("Invalid result reference JSON Pointer")
    if not path:
        return value
    current = value
    for token in path[1:].split("/"):
        if re.search(r"~(?![01])", token):
            raise ModelToolInputError("Invalid result reference escape")
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            if len(token) > 9 or int(token) >= len(current):
                raise ModelToolInputError("Result reference index does not exist")
            current = current[int(token)]
        else:
            raise ModelToolInputError("Result reference path does not exist")
    return current
def _record_hash(record):
    return canonical_hash({key: value for key, value in record.items() if key != "sha256"})
def validate_record(record):
    if (not isinstance(record, dict) or record.get("format") != FORMAT
            or not isinstance(record.get("call_id"), str) or IDENTITY.fullmatch(record["call_id"]) is None
            or not isinstance(record.get("name"), str) or not record["name"]
            or type(record.get("success")) is not bool or not isinstance(record.get("arguments"), dict)
            or type(record.get("result_available")) is not bool
            or not isinstance(record.get("bindings"), list)):
        raise ValueError("Invalid trusted invocation record")
    version = record.get("tool_version")
    if version is not None and (not isinstance(version, str) or VERSION.fullmatch(version) is None):
        raise ValueError("Invalid immutable tool version in invocation record")
    _json(record["arguments"])
    _json(record["result"])
    if (record.get("result_sha256") != canonical_hash(record["result"])
            or record.get("arguments_sha256") != canonical_hash(record["arguments"])
            or record.get("sha256") != _record_hash(record)):
        raise ValueError("Invocation ledger integrity mismatch")
def call_record(call_id, name, tool_version, success, arguments, result, bindings=(), *, result_available=True):
    'Trusted post-execution record of the exact resolved arguments and result.'
    if type(result_available) is not bool or (not result_available and result is not None):
        raise ValueError("An unavailable reference result must be explicitly represented as None")
    record = {"format": FORMAT, "call_id": call_id, "name": name,
              "tool_version": tool_version, "success": success, "arguments": _json(arguments),
              "result_available": result_available,
              "result": _json(result), "bindings": deepcopy(list(bindings)),
              "result_sha256": canonical_hash(result), "arguments_sha256": canonical_hash(arguments)}
    record["sha256"] = _record_hash(record)
    validate_record(record)
    return record
def resolve_arguments(arguments, ledger=()):
    "Resolve explicit references using only this episode's trusted prior calls."
    try:
        finite_inputs(arguments)
    except (ValueError, TypeError, RecursionError) as error:
        raise ModelToolInputError("Tool arguments must be a bounded finite JSON object") from error
    if not isinstance(ledger, (list, tuple)):
        raise ValueError("Trusted invocation ledger must be ordered")
    known = {}
    for record in ledger:
        validate_record(record)  # Corrupt executor state is not a model error.
        if record["call_id"] in known:
            raise ValueError("Duplicate call identity in trusted invocation ledger")
        known[record["call_id"]] = record
    bindings = []
    def walk(value, target_path):
        if isinstance(value, dict) and REFERENCE in value:
            ref = value[REFERENCE]
            if (set(value) != {REFERENCE} or not isinstance(ref, dict)
                    or set(ref) != {"call_id", "path"} or not isinstance(ref["call_id"], str)):
                raise ModelToolInputError("Malformed explicit result reference")
            source = known.get(ref["call_id"])
            if source is None or not source["success"] or not source["result_available"]:
                raise ModelToolInputError("Result reference must identify a successful call in this episode")
            resolved = deepcopy(_pointer(source["result"], ref["path"]))
            bindings.append({"source_call_id": source["call_id"], "source_tool_version": source["tool_version"],
                             "source_result_sha256": source["result_sha256"], "source_record_sha256": source["sha256"],
                             "source_path": ref["path"], "target_path": target_path,
                             "value_sha256": canonical_hash(resolved)})
            return resolved
        if isinstance(value, dict):
            return {key: walk(item, target_path+"/"+_escape(key)) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item, target_path+"/"+str(i)) for i, item in enumerate(value)]
        return value
    resolved = walk(arguments, "")
    try:
        finite_inputs(resolved)
    except (ValueError, TypeError, RecursionError) as error:
        raise ModelToolInputError("Resolved arguments exceed the input size limit") from error
    return resolved, bindings
def _witness(source, target, binding):
    if (binding.get("source_tool_version") != source["tool_version"]
            or binding.get("source_result_sha256") != source["result_sha256"]
            or binding.get("source_record_sha256") != source["sha256"]):
        raise ValueError("Binding source no longer matches the invocation ledger")
    try:
        original = _pointer(source["result"], binding["source_path"])
        actual = _pointer(target["arguments"], binding["target_path"])
    except (ModelToolInputError, KeyError) as error:
        raise ValueError("Binding points outside its trusted source/target") from error
    if canonical_hash(original) != binding.get("value_sha256") or canonical_hash(actual) != binding["value_sha256"]:
        raise ValueError("Binding no longer matches the actually executed arguments")
    return actual
def transition_feedback(source, target):
    'Classify observed explicit dataflow, not causal task-level contribution.'
    validate_record(source)
    validate_record(target)
    if (source["call_id"] == target["call_id"] or not source["success"] or not source["result_available"]
            or source["tool_version"] is None or target["tool_version"] is None):
        return "unknown"
    for binding in target["bindings"]:
        if not isinstance(binding, dict):
            raise ValueError("Malformed trusted binding receipt")
        if binding.get("source_call_id") != source["call_id"]:
            continue
        _witness(source, target, binding)
        return "verified" if target["success"] else "failed"
    return "unknown"
def _fits(value, schema):
    return bool(schema.get('type')) and not any(_schema_check(value, schema))
def _literal(value):
    return type(value) in (int, float) or isinstance(value, str) and bool(value.strip())
def _fields(value, path='', *, arrays=False):
    if len(path) > 1024:
        return
    if _literal(value):
        yield path, canonical_hash(value)
    elif isinstance(value, dict):
        for field, child in value.items():
            yield from _fields(child, path+'/'+_escape(field), arrays=arrays)
    elif isinstance(value, list) and arrays:
        for index, child in enumerate(value):
            yield from _fields(child, path+'/'+str(index), arrays=True)
def _contrast_sources(ledger, tools, frontier, positions=None):
    # Compare like-named output paths from different immutable producers.
    outputs = {}
    for index, call in enumerate(ledger[:frontier]):
        version = call['tool_version']
        if not call['success'] or not call['result_available'] or version is None:
            continue
        if tools is not None and version not in tools:
            continue
        inputs = {value for _, value in _fields(call['arguments'], arrays=True)}
        for path, value_hash in _fields(call['result']):
            if positions is not None:
                positions[path, version] = index
            outputs.setdefault(path, {}).setdefault(version, []).append(
                (_pointer(call['result'], path), value_hash, value_hash in inputs))
    return outputs
def _contrasts(outputs, target, schema, referenced):
    for field in schema['required']:
        value = target['arguments'].get(field)
        contract = schema['properties'][field]
        if len(field) > 128 or '/'+_escape(field) in referenced or not _literal(value) or not _fits(value, contract):
            continue
        actual = canonical_hash(value)
        for path, sources in outputs.items():
            eligible = {version: items[0][1] for version, items in sources.items()
                if len(items) == 1 and not items[0][2] and type(items[0][0]) is type(value)
                and _fits(items[0][0], contract)}
            for source, item in eligible.items():
                if item != actual:
                    continue
                for rival, other in eligible.items():
                    if rival != source:
                        key = (target['tool_version'], source, path, field, rival)
                        yield key, 'alias' if other == actual else 'separated'
def _literal_links(target, schema, referenced, available):
    for field in schema['required']:
        value = target['arguments'].get(field)
        if len(field) > 128 or '/'+_escape(field) in referenced or not _literal(value):
            continue
        if not _fits(value, schema['properties'][field]):
            continue
        value_hash = canonical_hash(value)
        sources = available.get(value_hash, ())
        if len(sources) == 1 and None not in sources:
            source, path = next(iter(sources))
            yield (target['tool_version'], source, path, field), value_hash
def operand_observations(ledger, tools, *, infer=False, frontiers=None, recurrence=None, orders=None, matches=None):
    'Read explicit transfers and unique literal candidates from a successful episode.'
    known, contracts, links = {}, {}, set()
    available, candidates = {}, set()
    for index, target in enumerate(ledger):
        validate_record(target)
        if target['call_id'] in known:
            raise ValueError('Duplicate operand call identity')
        version = target['tool_version']
        if target['success'] and version in tools and (target['bindings'] or available or frontiers and index in frontiers):
            if version not in contracts:
                spec = tools[version]
                contracts[version] = function_schema(spec['code'], spec['name'])
            schema = contracts[version]
            referenced = set()
            for binding in target['bindings']:
                source = known.get(binding['source_call_id'])
                if source is None or not source['success'] or not source['result_available']:
                    raise ValueError('Operand binding must refer to an earlier available call')
                value = _witness(source, target, binding)
                referenced.add(binding['target_path'])
                field = binding['target_path'].removeprefix('/')
                if (source['tool_version'] in tools and field in schema['required']
                        and len(field) <= 128 and _fits(value, schema['properties'][field])):
                    links.add((version, source['tool_version'], binding['source_path'], field))
            if frontiers is not None and index in frontiers:
                frontier = frontiers[index]
                if type(frontier) is not int or not 0 <= frontier <= index:
                    raise ValueError('Invalid operand decision frontier')
                positions = {} if orders is not None else None
                outputs = _contrast_sources(ledger, tools if matches is None else None, frontier, positions)
                if matches is not None:
                    # A new producer changes the visible group even outside the frozen catalog.
                    record_matches(*matches, outputs, target, schema, referenced)
                    outputs = {path: {v: items for v, items in sources.items() if v in tools}
                        for path, sources in outputs.items()}
                for key, state in _contrasts(outputs, target, schema, referenced):
                    candidates.add((key, state))
                    if orders is not None and state == 'separated':
                        _, source, path, _, rival = key
                        # Preserve the actual invocation order at this decision.
                        orders.setdefault(key, set()).add(min((source, rival), key=lambda v: positions[path, v]))
                if recurrence is not None:
                    literals = {}
                    for path, sources in outputs.items():
                        for producer, items in sources.items():
                            for _, digest, echo in items:
                                literals.setdefault(digest, set()).add(None if echo else (producer, path))
                    recurrence.update(_literal_links(target, schema, referenced, literals))
            elif infer and frontiers is None:
                candidates.update(_literal_links(target, schema, referenced, available))
        known[target['call_id']] = target
        if infer and frontiers is None and target['success'] and target['result_available'] and version in tools:
            inputs = {value for _, value in _fields(target['arguments'], arrays=True)}
            for path, value_hash in _fields(target['result']):
                # Keep input echoes as competing sources, never as literal evidence.
                source = (version, path) if value_hash not in inputs else None
                available.setdefault(value_hash, set()).add(source)
    return sorted(links), sorted(candidates)
def collect_operands(window, candidates, base):
    'Retain two witnesses for independent value variation.'
    for link, value in candidates:
        seen = window.get(link, ())
        if seen is None or (base, value) in seen:
            continue
        if any(base != prior_base and value != prior_value for prior_base, prior_value in seen):
            window[link] = None
        elif len(seen) < 2:
            # Two unmatched witnesses share a base or a value and cover future comparisons.
            window.pop(link, None)
            window[link] = (*seen, (base, value))
def collect_contrasts(window, candidates, base):
    'Keep opposing observations only across different base questions.'
    for link, state in candidates:
        seen = window.get(link, ())
        if seen is None or (base, state) in seen:
            continue
        if any(base != prior_base and state != prior_state for prior_base, prior_state in seen):
            window[link] = None
        elif len(seen) < 2:
            window[link] = (*seen, (base, state))
def _valid_witness(pair, contrast):
    if (not isinstance(pair, list) or len(pair) != 2
            or not isinstance(pair[0], str) or VERSION.fullmatch(pair[0]) is None):
        return False
    if contrast:
        return pair[1] in ('alias', 'separated')
    return isinstance(pair[1], str) and VERSION.fullmatch(pair[1]) is not None
def validate_operands(memory, tools):
    if not isinstance(memory, dict) or memory.get('format') not in (CONTRAST_BINDINGS, BINDINGS, LEGACY_BINDINGS, EXPOSED_BINDINGS):
        raise ValueError('Malformed operand memory')
    tables = ('targets',) if memory['format'] == LEGACY_BINDINGS else ('targets', 'proposals', 'pending')
    if set(memory) != {'format', *tables}:
        raise ValueError('Malformed operand memory fields')
    seen = set()
    for table in tables:
        if not isinstance(memory.get(table), dict):
            raise ValueError('Malformed operand table')
        for target, rows in memory[table].items():
            if target not in tools or not isinstance(rows, list):
                raise ValueError('Operand memory has an unknown target')
            for row in rows:
                contrast = memory['format'] == CONTRAST_BINDINGS and table != 'targets'
                fields = 4 if contrast else 3
                if (not isinstance(row, list) or len(row) != fields+(table == 'pending')
                        or any(not isinstance(value, str) for value in row[:fields])):
                    raise ValueError('Malformed operand link')
                source, path, field = row[:3]
                key = (target, *row[:fields])
                if (source not in tools or len(path) > 1024 or (path and not path.startswith('/'))
                        or re.search(r'~(?![01])', path) or not field.isidentifier() or len(field) > 128
                        or key in seen or key[:4] in seen
                        or contrast and (row[3] == source or row[3] not in tools)):
                    raise ValueError('Invalid or duplicate operand link')
                if table == 'pending':
                    support = row[-1]
                    if (not isinstance(support, list) or not 1 <= len(support) <= 2
                            or not all(_valid_witness(pair, contrast) for pair in support)):
                        raise ValueError('Malformed pending operand witnesses')
                    if len(support) == 2:
                        (base, value), (other_base, other_value) = support
                        if (base == other_base) == (value == other_value):
                            raise ValueError('Pending witnesses must share exactly one coordinate')
                seen.add(key)
def new_operands(*, contrast=False):
    return dict(format=CONTRAST_BINDINGS if contrast else BINDINGS, targets={}, proposals={}, pending={})
def operand_proposals(memory):
    if memory['format'] in (BINDINGS, CONTRAST_BINDINGS):
        return memory['proposals']
    proposals = memory.get('proposals', {})
    return {target: [*proposals.get(target, ()), *memory['targets'].get(target, ())]
            for target in sorted(proposals.keys() | memory['targets'].keys())}
def _links(table):
    return {(target, *row) for target, rows in table.items() for row in rows}
def operand_witnesses(memory):
    return {(target, *link): tuple(tuple(pair) for pair in support)
        for target, rows in memory.get('pending', {}).items() for *link, support in rows}
def _remember(table, links, limit):
    table = deepcopy(table)
    for target, *link in sorted(set(links)):
        existing = table.get(target, [])
        table[target] = ([item for item in existing if item != link]+[link])[-limit:]
    return table
def publish_operands(memory, explicit, witnesses, limit):
    targets = memory['targets'] if memory['format'] in (BINDINGS, CONTRAST_BINDINGS) else {}
    previous_proposals = operand_proposals(memory)
    known, proposed = _links(targets), _links(previous_proposals)
    result = new_operands(contrast=memory['format'] == CONTRAST_BINDINGS)
    result['targets'] = _remember(targets, explicit, limit)
    confirmed = _links(result['targets'])
    proposals = {link for link, support in witnesses.items()
        if support is None and link[:4] not in known | explicit}-proposed
    unused = {target: [row for row in rows if (target, *row[:3]) not in explicit]
              for target, rows in previous_proposals.items()}
    result['proposals'] = _remember({target: rows[-limit:] for target, rows in unused.items() if rows},
        proposals, limit)
    retained_proposals = _links(result['proposals'])
    active = confirmed | retained_proposals | explicit
    for (target, *link), support in witnesses.items():
        key = (target, *link)
        if support is not None and key not in active and key[:4] not in active:
            result['pending'].setdefault(target, []).append([*link, [list(pair) for pair in support]])
    result['pending'] = {target: rows[-limit:] for target, rows in result['pending'].items()}
    report = dict(new_literal_proposals=len(proposals & retained_proposals),
        new_confirmed_links=len(confirmed-known), confirmed_proposals=len(confirmed & {link[:4] for link in proposed}),
        proposals=len(retained_proposals), pending=sum(map(len, result['pending'].values())))
    if result['format'] == CONTRAST_BINDINGS:
        supports = [{state for _, state in row[-1]} for rows in result['pending'].values() for row in rows]
        report['pending_contrasts'] = dict(alias_only=supports.count({'alias'}),
            separated_only=supports.count({'separated'}), same_question=supports.count({'alias', 'separated'}))
    return result, report
OPERAND_PROBE_FORMAT = 'evocond_operand_probe_v1'
OPERAND_PROBE_MODES = ('withheld', 'confirmed', 'deployed')
SOURCE_LOOKUP_MODES = ('control', 'reminder', 'route', 'guided')
SOURCE_LOOKUP_RESULTS = ('correct', 'wrong', 'other', 'not_reached', 'decision_changed', 'revised')
SOURCE_LOOKUP_ORACLES = ('passed', 'failed', 'execution_failed', 'unavailable', 'unscored')
WITNESS_ARMS = ('alias', 'separated')
ROLE_ARMS = ('identity', 'consensus')
ORDER_ARMS = (*ROLE_ARMS, 'localized', 'conditional', 'pooled')
MATCH_ARMS = ('singleton', 'frequency', 'intersection')
WITNESS_POLICIES = WITNESS_ARMS+ORDER_ARMS+MATCH_ARMS
ORDER_MINIMUM = 2
ORDER_SUPPORT_GRID = (1, 2, 4, 8)
WITNESS_FAMILY_LIMIT = 2048
WITNESS_QUESTION_LIMIT = 64
def _reserve(table, key, limit, parallel=None):
    # Stable keys prevent evicted questions from returning with incomplete evidence.
    if key not in table and len(table) >= limit:
        last = max(table)
        if key >= last:
            return False
        del table[last]
        if parallel is not None:
            parallel.pop(last, None)
    return True
def _group_values(sources, kind, contract):
    # Keep producer order and reject ambiguous call identities and echoes.
    group = {}
    for version, outputs in sources.items():
        if not any(type(value).__name__ == kind and _fits(value, contract) for value, _, _ in outputs):
            continue
        if len(outputs) != 1 or outputs[0][2]:
            return {}
        group[version] = outputs[0][1]
    return group
def record_matches(pool, base, outputs, target, schema, referenced):
    for field in schema['required']:
        value = target['arguments'].get(field)
        contract = schema['properties'][field]
        if (len(field) > 128 or '/'+_escape(field) in referenced or not _literal(value)
                or not _fits(value, contract)):
            continue
        kind, actual = type(value).__name__, canonical_hash(value)
        for path, sources in outputs.items():
            values = _group_values(sources, kind, contract)
            if len(values) < 2:
                continue
            # Each bit denotes a producer still consistent with this exact argument.
            mask = sum(1 << i for i, digest in enumerate(values.values()) if digest == actual)
            full = (1 << len(values))-1
            if mask in (0, full):
                continue
            family = [target['tool_version'], path, field, kind, list(values)]
            key = canonical_hash(family)
            if not _reserve(pool, key, WITNESS_FAMILY_LIMIT):
                continue
            questions = pool.setdefault(key, dict(family=family, questions={}))['questions']
            if not _reserve(questions, base, WITNESS_QUESTION_LIMIT):
                continue
            # Repeated rollouts narrow one question without adding support.
            remaining, direct = questions.get(base, (full, full))
            questions[base] = [remaining & mask, direct & mask if mask.bit_count() == 1 else direct]
def validate_match_pool(pool):
    if not isinstance(pool, dict) or len(pool) > WITNESS_FAMILY_LIMIT:
        raise ValueError('Invalid source match pool')
    for key, row in pool.items():
        if (not isinstance(row, dict) or set(row) != {'family', 'questions'}
                or not isinstance(row['family'], list) or len(row['family']) != 5):
            raise ValueError('Invalid source match record')
        target, path, field, kind, versions = row['family']
        questions = row['questions']
        if (not isinstance(versions, list) or len(versions) < 2
                or any(not isinstance(v, str) or not VERSION.fullmatch(v) for v in (target, *versions))
                or len(versions) != len(set(versions)) or kind not in ('int', 'float', 'str')
                or not isinstance(path, str) or len(path) > 1024 or path and not path.startswith('/')
                or re.search(r'~(?![01])', path) or not isinstance(field, str) or not field.isidentifier()
                or len(field) > 128 or canonical_hash(row['family']) != key
                or not isinstance(questions, dict) or not 1 <= len(questions) <= WITNESS_QUESTION_LIMIT):
            raise ValueError('Invalid ordered source group')
        full = (1 << len(versions))-1
        for base, masks in questions.items():
            if (not isinstance(base, str) or not VERSION.fullmatch(base) or not isinstance(masks, list)
                    or len(masks) != 2 or any(type(m) is not int or not 0 <= m <= full for m in masks)
                    or masks[0] == full or masks[0] & masks[1] != masks[0]
                    or masks[1] != full and masks[1].bit_count() > 1
                    or len(versions) == 2 and masks[0] != masks[1]):
                raise ValueError('Invalid per-question source intersection')
def fit_match_banks(memory, pool, limit):
    validate_match_pool(pool)
    banks = {arm: dict(memory, match_rules={}) for arm in MATCH_ARMS}
    counts = dict(complementary=0, within_question=0, direct=0, conflict=0, unresolved=0)
    for _, row in sorted(pool.items()):
        target, path, field, kind, versions = row['family']
        readings = row['questions'].values()
        if len(readings) < ORDER_MINIMUM or len(banks['intersection']['match_rules'].get(target, ())) >= limit:
            continue
        full = (1 << len(versions))-1
        joint = single = full
        support = 0
        for remaining, direct in readings:
            joint &= remaining
            single &= direct
            support += direct != full
        if not joint:
            reason = 'conflict'
        elif joint.bit_count() > 1:
            reason = 'unresolved'
        elif support:
            reason = 'direct'
        elif any(mask.bit_count() == 1 for mask, _ in readings):
            reason = 'within_question'
        else:
            reason = 'complementary'
        counts[reason] += 1
        # A unique intersection also wins a frequency vote. Conflicts separate the two rules.
        votes = [sum(bool(mask & (1 << i)) for mask, _ in readings) for i in range(len(versions))]
        peak = max(votes)
        frequency = 1 << votes.index(peak) if peak >= ORDER_MINIMUM and votes.count(peak) == 1 else 0
        for arm, mask in (('singleton', single if support >= ORDER_MINIMUM else full),
                ('frequency', frequency), ('intersection', joint)):
            winner = versions[mask.bit_length()-1] if mask.bit_count() == 1 else None
            banks[arm]['match_rules'].setdefault(target, []).append([path, field, kind, versions, winner, reason])
    return banks, dict(retained_groups=len(pool), published_groups=sum(counts.values()), by_evidence=counts)
def witness_selection(readings):
    aliases, separated = [], []
    for task, values in sorted(readings.items()):
        if values == {None}:
            aliases.append(task)
        elif len(values) == 1 and None not in values:
            separated.append((task, next(iter(values))))
    if len(aliases) < 2 or not separated:
        return None
    replacement, winner = separated[0]
    return winner, dict(common=aliases[0], repeat=aliases[1], separating=replacement,
        alias_questions=len(aliases), separating_questions=len(separated),
        mixed_questions=sum(len(values) > 1 for values in readings.values()),
        competing_directions=len({source for _, source in separated}) > 1)
def witness_pair(family, winner, sample):
    target, path, slot, left, right = family
    links = [(target, source, path, slot, rival) for source, rival in ((left, right), (right, left))]
    common = [(link, 'alias') for link in links]
    separating = [(link, 'separated') for link in links if link[1] == winner]
    return {'alias': [(sample['common'], common), (sample['repeat'], common)],
        'separated': [(sample['common'], common), (sample['separating'], separating)]}
def record_witnesses(pool, candidates, base, orders=None):
    for (target, source, path, slot, rival), state in candidates:
        family = [target, path, slot, *sorted((source, rival))]
        key = canonical_hash(family)
        if not _reserve(pool, key, WITNESS_FAMILY_LIMIT):
            continue
        if key not in pool:
            pool[key] = dict(family=family, questions={})
            if orders is not None:
                pool[key]['orders'] = {}
        row = pool[key]
        readings = row['questions']
        if not _reserve(readings, base, WITNESS_QUESTION_LIMIT, row.get('orders')):
            continue
        value = '' if state == 'alias' else source
        readings[base] = sorted({*readings.get(base, ()), value})
        if orders is not None and 'orders' in row and state == 'separated':
            earlier = orders.get((target, source, path, slot, rival))
            if not earlier or not set(earlier) <= {source, rival}:
                raise ValueError('A separating witness needs the observed order of these two producers')
            right = family[4]
            codes = {2*int(first == right)+int(source == right) for first in earlier}
            row['orders'][base] = sorted(codes.union(row['orders'].get(base, ())))
def validate_witness_pool(pool):
    if not isinstance(pool, dict) or len(pool) > WITNESS_FAMILY_LIMIT:
        raise ValueError('Invalid bounded witness pool')
    for key, row in pool.items():
        if not isinstance(row, dict) or set(row) not in ({'family', 'questions'}, {'family', 'questions', 'orders'}):
            raise ValueError('Invalid witness family record')
        family, questions = row['family'], row['questions']
        if (not isinstance(family, list) or len(family) != 5 or any(not isinstance(item, str) for item in family)
                or canonical_hash(family) != key or any(VERSION.fullmatch(family[i]) is None for i in (0, 3, 4))
                or family[3] >= family[4] or len(family[1]) > 1024 or family[1] and not family[1].startswith('/')
                or re.search(r'~(?![01])', family[1]) or not family[2].isidentifier() or len(family[2]) > 128
                or not isinstance(questions, dict) or not 1 <= len(questions) <= WITNESS_QUESTION_LIMIT):
            raise ValueError('Invalid witness family or retained questions')
        for base, readings in questions.items():
            if (not isinstance(base, str) or VERSION.fullmatch(base) is None or not isinstance(readings, list)
                    or not readings or any(value not in ('', family[3], family[4]) for value in readings)
                    or readings != sorted(set(readings))):
                raise ValueError('Invalid per-question witness readings')
        if 'orders' in row:
            orders = row['orders']
            expected = {base for base, values in questions.items() if any(values)}
            if not isinstance(orders, dict) or orders.keys() != expected:
                raise ValueError('Missing invocation order for a separating question')
            for base, codes in orders.items():
                if (not isinstance(codes, list) or not codes or any(type(code) is not int or not 0 <= code < 4 for code in codes)
                        or codes != sorted(set(codes)) or {family[3+code%2] for code in codes} != set(questions[base])-{''}):
                    raise ValueError('Ordered witness disagrees with its recorded source')
def order_predictions(codes):
    # Each rule maps the earlier producer (left or right) to the consumed producer.
    rules = ((0, 0), (1, 1), (0, 1), (1, 0))
    survivors = [rule for rule in rules if all(rule[code//2] == code%2 for code in codes)]
    def consensus(plausible):
        return [next(iter(votes)) if len(votes) == 1 else None
            for votes in ({rule[i] for rule in plausible} for i in range(2))]
    return consensus([rule for rule in survivors if rule[0] == rule[1]]), consensus(survivors)
def conditional_order_banks(memory, pool, rules, minimums, *, share_agreement=False):
    # Keep the same published families while varying independent support per order.
    banks = {minimum: dict(memory, role_rules={}) for minimum in minimums}
    for target, rows in rules.items():
        for left, path, slot, right, _, _ in rows:
            key = canonical_hash([target, path, slot, left, right])
            observations = pool[key]['orders'].values()
            cells = [{source: sum(2*order+source in codes for codes in observations) for source in range(2)}
                for order in range(2)]
            supported = [tuple(source for source, count in cell.items() if count) for cell in cells]
            # Both orders must support the same source before sharing independent questions.
            share = share_agreement and len(supported[0]) == 1 and supported[0] == supported[1]
            for minimum, bank in banks.items():
                if share and len(observations) >= minimum:
                    votes = [supported[0][0]]*2
                else:
                    votes = [present[0] if len(present) == 1 and cell[present[0]] >= minimum else None
                        for present, cell in zip(supported, cells, strict=True)]
                bank['role_rules'].setdefault(target, []).append([left, path, slot, right, *votes])
    return banks
def fit_role_banks(memory, pool, limit, *, arms=ROLE_ARMS):
    banks = {arm: dict(memory, role_rules={}) for arm in ROLE_ARMS}
    kept, qualified, crossed, inconsistent = {}, 0, 0, 0
    for key, row in sorted(pool.items()):
        if 'orders' not in row:
            raise ValueError('This checkpoint lacks observed producer order; use an order-aware training run')
        if len(row['orders']) < ORDER_MINIMUM:
            continue
        qualified += 1
        target, path, slot, left, right = row['family']
        if kept.get(target, 0) >= limit:
            continue
        kept[target] = kept.get(target, 0)+1
        codes = {code for events in row['orders'].values() for code in events}
        identity, consensus = order_predictions(codes)
        crossed += len({code//2 for code in codes}) == 2
        inconsistent += consensus == [None, None]
        for arm, votes in zip(ROLE_ARMS, (identity, consensus)):
            banks[arm]['role_rules'].setdefault(target, []).append([left, path, slot, right, *votes])
    local_arms = {arm: minimum for arm, minimum in (('localized', 1), ('conditional', ORDER_MINIMUM)) if arm in arms}
    if local_arms:
        local_banks = conditional_order_banks(memory, pool, banks['consensus']['role_rules'], local_arms.values())
        banks.update({arm: local_banks[minimum] for arm, minimum in local_arms.items()})
    if 'pooled' in arms:
        banks['pooled'] = conditional_order_banks(memory, pool, banks['consensus']['role_rules'],
            (ORDER_MINIMUM,), share_agreement=True)[ORDER_MINIMUM]
    return banks, dict(retained_families=len(pool), eligible_families=qualified, published_families=sum(kept.values()),
        both_orders_seen=crossed, inconsistent_families=inconsistent, minimum_separating_questions=ORDER_MINIMUM)
def fit_witness_banks(memory, pool, limit):
    windows = {arm: {} for arm in WITNESS_ARMS}
    matched, conflicts = 0, 0
    for _, row in sorted(pool.items()):
        readings = {task: {value or None for value in values} for task, values in row['questions'].items()}
        selected = witness_selection(readings)
        if selected is None:
            continue
        matched += 1
        winner, sample = selected
        conflicts += sample['competing_directions']
        for arm, pair in witness_pair(row['family'], winner, sample).items():
            for base, candidates in pair:
                collect_contrasts(windows[arm], candidates, base)
    banks = {arm: publish_operands(memory, set(), window, limit)[0] for arm, window in windows.items()}
    return banks, dict(retained_families=len(pool), matched_families=matched, conflicting_families=conflicts,
        witnesses_per_family=2, published_proposals={arm: sum(map(len, bank['proposals'].values())) for arm, bank in banks.items()})
SOURCE_PROBE_FORMAT = 'evocond_source_probe_v1'
SOURCE_TRACE_FORMAT = 'evocond_source_trace_v1'
SOURCE_ARMS = ('correct', 'decoy')
SOURCE_UNSCORED = ('consumer_not_reached', 'natural_call_failed', 'decision_not_observed', 'source_not_observed',
    'shared_input_mismatch', 'reviewed_values_changed', 'decision_changed',
    'type_mismatch', 'equal_values', 'natural_argument_unmatched', 'schema_rejected',
    'replay_failed', 'natural_replay_changed', 'correct_oracle_failed')
def operand_probe(value):
    controls = ('checkpoint_sha256', 'dataset_sha256', 'protocol_sha256', 'source_sha256', 'environment_sha256')
    fields = {'format', 'mode', 'split'}
    if isinstance(value, dict) and 'collect_source_traces' in value:
        if (value.get('mode') != 'withheld' or value['collect_source_traces'] is not True
                or 'source_cases_sha256' in value):
            raise ValueError('Collect source traces in a separate hints-withheld attempt')
        fields.add('collect_source_traces')
    if isinstance(value, dict) and 'source_cases_sha256' in value:
        if value.get('mode') != ('deployed' if {'source_lookup', 'witness_arm'} & value.keys() else 'withheld'):
            raise ValueError('Source substitution uses the hints-withheld trajectory')
        controls += ('source_cases_sha256',)
    if isinstance(value, dict) and 'source_lookup' in value:
        if (value['source_lookup'] not in SOURCE_LOOKUP_MODES or 'source_cases_sha256' not in controls
                or type(value.get('source_lookup_budget')) is not int or value['source_lookup_budget'] < 1):
            raise ValueError('Source lookup requires a deployed operand evaluation with sealed cases')
        fields.update(('source_lookup', 'source_lookup_budget'))
    if isinstance(value, dict) and 'source_choices' in value:
        if (value['source_choices'] is not True or 'source_cases_sha256' not in controls
                or {'source_lookup', 'witness_arm'} & value.keys()):
            raise ValueError('Source choice capture requires a sealed source substitution attempt')
        fields.add('source_choices')
    if isinstance(value, dict) and 'witness_arm' in value:
        if (value['witness_arm'] not in WITNESS_POLICIES or 'source_cases_sha256' not in controls
                or value.get('split') != 'test' or 'source_lookup' in value
                or type(value.get('witness_tool_budget')) is not int or value['witness_tool_budget'] < 1):
            raise ValueError('Witness deployment requires sealed test cases and its common tool budget')
        fields.update(('witness_arm', 'witness_tool_budget'))
        controls += ('witness_pool_sha256',)
    if (not isinstance(value, dict) or set(value) != fields.union(controls)
            or value['format'] != OPERAND_PROBE_FORMAT or value['mode'] not in OPERAND_PROBE_MODES
            or value['split'] not in ('validation', 'test')
            or any(not isinstance(value[key], str) or not re.fullmatch('[a-f0-9]{64}', value[key])
                   for key in controls)):
        raise ValueError('Invalid frozen operand probe controls')
    return dict(value)
def source_cases(value):
    'Validate independent source annotations before running the actor.'
    def pointer(path):
        return (isinstance(path, str) and len(path) <= 1024 and (not path or path.startswith('/'))
                and re.search(r'~(?![01])', path) is None)
    def selector(item, field):
        return (isinstance(item, dict) and set(item) == {'tool_version', 'occurrence', field}
                and isinstance(item['tool_version'], str) and VERSION.fullmatch(item['tool_version']) is not None
                and type(item['occurrence']) is int and 1 <= item['occurrence'] <= 1000)
    if (not isinstance(value, dict) or set(value)-{'format', 'cases', 'preparation'}
            or value.get('format') != SOURCE_PROBE_FORMAT
            or not isinstance(value.get('cases'), dict) or not value['cases']):
        raise ValueError('Source probe requires a nonempty annotated case manifest')
    if 'preparation' in value:
        context = value['preparation']
        hashes = {'checkpoint_sha256', 'dataset_sha256', 'trace_sha256', 'gold_sha256', 'truth_sha256'}
        if (not isinstance(context, dict) or set(context) != hashes|{'split', 'selected'}
                or context['split'] not in ('validation', 'test') or not isinstance(context['selected'], dict)
                or context['selected'].keys() != value['cases'].keys()
                or any(not isinstance(item, str) or VERSION.fullmatch(item) is None
                    for item in [*(context[key] for key in hashes), *context['selected'].values()])):
            raise ValueError('Invalid source preparation or holdout provenance')
    for task, case in value['cases'].items():
        if (not isinstance(task, str) or VERSION.fullmatch(task) is None or not isinstance(case, dict)
                or set(case)-{'verified_values', 'decision', 'input_match'} != {'consumer', 'correct', 'decoy', 'shared_input', 'oracle'}):
            raise ValueError('Invalid source probe question or case fields')
        target = case['consumer']
        if (not selector(target, 'argument') or not isinstance(target['argument'], str)
                or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', target['argument'])):
            raise ValueError('Identify the immutable consumer and a top-level argument')
        if not all(selector(case[arm], 'path') and pointer(case[arm]['path']) for arm in SOURCE_ARMS):
            raise ValueError('Identify each producer occurrence and output path')
        if all(case['correct'][key] == case['decoy'][key] for key in ('tool_version', 'occurrence')):
            raise ValueError('Source substitution requires two distinct producer calls')
        shared = case['shared_input']
        if shared is not None and (not isinstance(shared, dict) or set(shared) != set(SOURCE_ARMS)
                or not all(pointer(path) for path in shared.values())):
            raise ValueError('Shared input needs one input pointer per source')
        if 'input_match' in case:
            match = case['input_match']
            if (not isinstance(match, dict) or set(match) != {'prefix_calls', 'output_candidates', 'slot_type'}
                    or any(type(match[key]) is not int or match[key] < 2 for key in ('prefix_calls', 'output_candidates'))
                    or match['slot_type'] not in ('str', 'int', 'float') or 'preparation' not in value or 'decision' not in case):
                raise ValueError('Input matching requires a sealed prefix and exact matching characteristics')
        if 'verified_values' in case or 'preparation' in value:
            verified = case.get('verified_values')
            fields = set(SOURCE_ARMS) | ({'shared_input'} if shared is not None else set())
            if (shared is None and 'input_match' not in case or not isinstance(verified, dict) or set(verified) != fields
                    or any(not isinstance(item, str) or VERSION.fullmatch(item) is None for item in verified.values())
                    or verified['correct'] == verified['decoy']):
                raise ValueError('Prepared cases require distinct independently verified source values')
        if 'decision' in case:
            decision = case['decision']
            if (not isinstance(decision, dict) or set(decision) != {'prefix_sha256', 'other_arguments_sha256'}
                    or any(not isinstance(item, str) or VERSION.fullmatch(item) is None for item in decision.values())):
                raise ValueError('Invalid sealed source decision')
        oracle = case['oracle']
        if not isinstance(oracle, dict) or set(oracle) != {'path', 'equals'} or not pointer(oracle['path']):
            raise ValueError('A source case needs an independently specified consumer-result oracle')
        _json(oracle['equals'])
    return deepcopy(value)
def _choice_packet(call, prior, field, sources, refs, arguments, registry, history):
    'Keep the selector input separate from annotation and replay outcomes.'
    tools = registry['semantic']
    consumer = call['tool_version']
    order = sorted(sources, key=lambda key: (sources[key]['tool_version'], refs[key]['call_id'], refs[key]['path']))
    candidates = [dict(source=refs[key], version=sources[key]['tool_version'], arguments=arguments[key]) for key in order]
    catalog = {version: {key: tools[version][key] for key in ('name', 'description', 'returns')}
        for version in sorted({consumer, *(item['version'] for item in candidates)})}
    catalog[consumer]['parameters'] = function_schema(tools[consumer]['code'], tools[consumer]['name'])
    data = dict(history=history, prefix=[{key: row[key] for key in ('call_id', 'name', 'tool_version',
        'success', 'arguments', 'result', 'result_available')} for row in prior], catalog=catalog,
        consumer=consumer, consumer_name=call['name'], slot=field, candidates=candidates)
    votes = {}
    schemas = [dict(name=call['name'], tool_version=consumer)]
    locations = {(ref['call_id'], ref['path']) for ref in refs.values()}
    for arm, memory in (('recurrence', 'operand_recurrence'), ('evocond', 'operands')):
        hints = operands(registry[memory], tools, schemas, prior, allow_proposals=True, slot=field, locations=locations)
        reference = hints[0]['value'][REFERENCE] if hints else None
        votes[arm] = next((index for index, candidate in enumerate(candidates) if candidate['source'] == reference), None)
    return dict(data=data, sha256=canonical_hash(data), votes=votes)
def source_anchor(case, call, ledger, registry, hints, *, frontier, choice_state=None):
    'Capture a single realized consumer call and its prior state.'
    target = case['consumer']
    version, field = target['tool_version'], target['argument']
    if call['tool_version'] != version or sum(row['tool_version'] == version for row in ledger)+1 != target['occurrence']:
        return None
    common = dict(consumer=version, argument=field, prefix_sha256=canonical_hash([row['sha256'] for row in ledger]),
        shared_input='pending' if case['shared_input'] is not None else 'unannotated', hint='unavailable')
    if not call['success'] or not call['result_available']:
        return dict(common, status='natural_call_failed')
    if frontier is None:
        return dict(common, status='decision_not_observed')
    if type(frontier) is not int or not 0 <= frontier <= len(ledger):
        raise ValueError('Source probe decision frontier is inconsistent with the call ledger')
    prior = ledger[:frontier]
    common['decision_prefix_sha256'] = canonical_hash([row['sha256'] for row in prior])
    sources, values, refs = {}, {}, {}
    try:
        for arm in SOURCE_ARMS:
            item = case[arm]
            matches = [row for row in prior if row['tool_version'] == item['tool_version']]
            if len(matches) < item['occurrence']:
                return dict(common, status='source_not_observed')
            source = matches[item['occurrence']-1]
            if not source['success'] or not source['result_available']:
                return dict(common, status='source_not_observed')
            sources[arm] = source
            refs[arm] = {'call_id': source['call_id'], 'path': item['path']}
            values[arm] = _pointer(source['result'], item['path'])
    except ModelToolInputError:
        return dict(common, status='source_not_observed')
    common['producer_receipts_sha256'] = {arm: sources[arm]['sha256'] for arm in SOURCE_ARMS}
    value_hashes = {arm: canonical_hash(value) for arm, value in values.items()}
    common['source_value_sha256'] = value_hashes
    if case['shared_input'] is not None:
        try:
            inputs = [canonical_hash(_pointer(sources[arm]['arguments'], case['shared_input'][arm]))
                for arm in SOURCE_ARMS]
        except ModelToolInputError:
            return dict(common, status='shared_input_mismatch', shared_input='mismatch')
        if inputs[0] != inputs[1]:
            return dict(common, status='shared_input_mismatch', shared_input='mismatch')
        common['shared_input'] = 'matched'
        common['shared_input_sha256'] = inputs[0]
    elif 'input_match' in case:
        left, right = ({value for _, value in _fields(sources[arm]['arguments'], arrays=True)} for arm in SOURCE_ARMS)
        if not left or not right or left & right:
            return dict(common, status='shared_input_mismatch', shared_input='mismatch')
        common['shared_input'] = 'disjoint'
    verified = case.get('verified_values')
    checked = dict(value_hashes, shared_input=common['shared_input_sha256']) if 'shared_input_sha256' in common else value_hashes
    if verified is not None and verified != checked:
        return dict(common, status='reviewed_values_changed')
    arguments = call['arguments']
    untouched = {key: value for key, value in arguments.items() if key != field}
    common['other_arguments_sha256'] = canonical_hash(untouched)
    if 'decision' in case and case['decision'] != dict(prefix_sha256=common['decision_prefix_sha256'],
            other_arguments_sha256=common['other_arguments_sha256']):
        return dict(common, status='decision_changed')
    positions = {row['call_id']: index for index, row in enumerate(prior)}
    common['recency'] = max(SOURCE_ARMS, key=lambda arm: positions[sources[arm]['call_id']])
    hint = next((item for item in hints if item['tool'] == call['name'] and item['argument'] == field), None)
    common['hint'] = (next((arm for arm in SOURCE_ARMS if refs[arm] == hint['value'][REFERENCE]), 'other')
        if hint is not None else 'absent')
    if hint is not None:
        common['hint_tier'] = hint.get('status', 'confirmed')
    binding = next((item for item in call['bindings'] if item['target_path'] == '/'+_escape(field)), None)
    common['observed_binding'] = (next((arm for arm in SOURCE_ARMS
        if refs[arm] == {'call_id': binding['source_call_id'], 'path': binding['source_path']}), 'other')
        if binding is not None else 'literal')
    if type(values['correct']) is not type(values['decoy']):
        return dict(common, status='type_mismatch')
    if value_hashes['correct'] == value_hashes['decoy']:
        return dict(common, status='equal_values')
    observed = canonical_hash(arguments[field]) if field in arguments else None
    natural = next((arm for arm in SOURCE_ARMS if value_hashes[arm] == observed), None)
    if natural is None:
        return dict(common, status='natural_argument_unmatched')
    spec = registry['semantic'].get(version)
    if spec is None:
        raise ValueError('Source probe consumer version is missing from the private registry')
    prepared = {}
    try:
        for arm in SOURCE_ARMS:
            # Resolve only the edited slot; leave every other resolved argument literal.
            bound, _ = resolve_arguments({field: {REFERENCE: refs[arm]}}, [sources[arm]])
            prepared[arm] = {**deepcopy(untouched), **bound}
            validate_arguments(spec['code'], spec['name'], prepared[arm])
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return dict(common, status='schema_rejected')
    receipt = dict(common, status='ready', natural_source_value=natural, natural_result_sha256=call['result_sha256'])
    if choice_state is not None:
        bank, history = choice_state
        receipt['choice'] = _choice_packet(call, prior, field, sources, refs, prepared,
            dict(registry, operands=bank['operands'], operand_recurrence=bank['operand_recurrence']), history)
    return dict(receipt, replay=dict(spec=deepcopy(spec), arguments=prepared))
def replay_source(anchor, oracle, backend, *, task):
    'Replay both validated calls on fresh isolated executions and score the consumer.'
    if anchor is None:
        return dict(status='consumer_not_reached', hint='unavailable', shared_input='pending')
    if anchor['status'] != 'ready':
        return dict(anchor)
    from control.dynamic import _run, digest
    spec = anchor['replay']
    receipt = {key: value for key, value in anchor.items() if key != 'replay'}
    order = SOURCE_ARMS if digest([task, 'source_replay'])[0] in '01234567' else SOURCE_ARMS[::-1]
    results = {arm: _run(backend, spec['spec'], spec['arguments'][arm], 15.0) for arm in order}
    cells = {}
    for arm, result in results.items():
        success = result['run_success'] and 'result' in result
        matched = False
        if success:
            try:
                matched = canonical_hash(_pointer(result['result'], oracle['path'])) == canonical_hash(oracle['equals'])
            except ModelToolInputError:
                pass
        cells[arm] = dict(success=success, oracle=matched,
            arguments_sha256=canonical_hash(spec['arguments'][arm]),
            result_sha256=canonical_hash(result['result']) if success else None)
    receipt.update(cells=cells, execution_order=list(order))
    if not all(cell['success'] for cell in cells.values()):
        return dict(receipt, status='replay_failed')
    if cells[anchor['natural_source_value']]['result_sha256'] != anchor['natural_result_sha256']:
        return dict(receipt, status='natural_replay_changed')
    if not cells['correct']['oracle']:
        return dict(receipt, status='correct_oracle_failed')
    return dict(receipt, status='invariant' if cells['decoy']['oracle'] else 'sensitive')
def _match_choices(rules, outputs, positions, ledger, schema, blocked, slot, locations, audit):
    choices = {}
    for path, field, kind, versions, winner, reason in rules:
        if field not in schema['required'] or field in blocked or slot is not None and field != slot:
            continue
        values = _group_values(outputs.get(path, {}), kind, schema['properties'][field])
        if list(values) != versions:
            continue
        if audit is not None:
            audit.append(reason)
        if winner is None or list(values.values()).count(values[winner]) != 1:
            continue
        ref = ledger[positions[path, winner]]['call_id'], path
        if locations is None or ref in locations:
            choices.setdefault(field, set()).add(ref)
    return choices
def operands(memory, tools, schemas, ledger, *, allow_proposals=False, slot=None, locations=None, match_audit=None):
    'Offer one unambiguous live operand per visible tool.'
    available = {}
    for call in ledger:
        if call['success'] and call['result_available'] and call['tool_version'] in tools:
            available.setdefault(call['tool_version'], []).append(call)
    contrast = memory['format'] == CONTRAST_BINDINGS
    tables = [(memory['targets'], False)] if memory['format'] in (BINDINGS, CONTRAST_BINDINGS) else []
    if allow_proposals:
        tables.append((operand_proposals(memory), True))
    roles = memory.get('role_rules', {}) if allow_proposals else {}
    indices = {call['call_id']: i for i, call in enumerate(ledger)} if roles else {}
    groups = memory.get('match_rules', {}) if allow_proposals else {}
    positions = {}
    outputs = _contrast_sources(ledger, None, len(ledger), positions) if groups else {}
    hints = []
    for tool in schemas:
        target = tool['tool_version']
        if target not in roles and target not in groups and not any(target in table for table, _ in tables):
            continue
        spec = tools[target]
        schema = function_schema(spec['code'], spec['name'])
        blocked = set()
        for table, provisional in tables:
            choices = {}
            if provisional and target in roles:
                choices = role_choices(roles[target], available, indices, schema, blocked, slot, locations)
            if provisional and target in groups:
                choices = _match_choices(groups[target], outputs, positions, ledger, schema, blocked,
                    slot, locations, match_audit)
            for version, path, field, *rivals in table.get(target, ()):
                if field not in schema['required'] or field in blocked or (slot is not None and slot != field):
                    continue
                contract = schema['properties'][field]
                def eligible(producer):
                    for call in available.get(producer, ()):
                        if locations is not None and (call['call_id'], path) not in locations:
                            continue
                        try:
                            value = _pointer(call['result'], path)
                        except ModelToolInputError:
                            continue
                        if not _fits(value, contract):
                            continue
                        digest = canonical_hash(value)
                        if provisional and any(digest == item for _, item in _fields(call['arguments'], arrays=True)):
                            continue
                        yield call['call_id'], value, digest
                sources = list(eligible(version))
                if provisional and contrast:
                    competitors = list(eligible(rivals[0]))
                    if len(sources) != 1 or len(competitors) != 1:
                        continue
                    _, value, digest = sources[0]
                    _, other, other_digest = competitors[0]
                    if not _literal(value) or type(value) is not type(other) or digest == other_digest:
                        continue
                for call_id, _, _ in sources:
                    choices.setdefault(field, set()).add((call_id, path))
            field = next((field for field in schema['required']
                if len(choices.get(field, ())) == 1 and None not in choices[field]), None)
            if field is not None:
                call_id, path = next(iter(choices[field]))
                hint = dict(tool=tool['name'], argument=field, value={REFERENCE: dict(call_id=call_id, path=path)})
                if provisional:
                    hint['status'] = 'proposed'
                hints.append(hint)
                break
            blocked.update(choices)
    return hints
def role_choices(rules, available, indices, schema, blocked, slot, locations):
    choices, cache = {}, {}
    def candidate(version, path):
        if (version, path) not in cache:
            found = []
            for call in available.get(version, ()):
                try:
                    value = _pointer(call['result'], path)
                except ModelToolInputError:
                    continue
                if _literal(value):
                    found.append((call, value))
            match = None
            if len(found) == 1:
                call, value = found[0]
                digest = canonical_hash(value)
                if (locations is None or (call['call_id'], path) in locations) and all(
                        digest != item for _, item in _fields(call['arguments'], arrays=True)):
                    match = call['call_id'], value, digest
            cache[version, path] = match
        return cache[version, path]
    for left, path, field, right, on_left, on_right in rules:
        if field not in schema['required'] or field in blocked or slot is not None and field != slot:
            continue
        a, b = candidate(left, path), candidate(right, path)
        if (a is None or b is None or type(a[1]) is not type(b[1]) or a[2] == b[2]
                or not all(_fits(item[1], schema['properties'][field]) for item in (a, b))):
            continue
        vote = on_left if indices[a[0]] < indices[b[0]] else on_right
        choices.setdefault(field, set()).add(None if vote is None else ((a, b)[vote][0], path))
    return choices
def lookup_plan(memory, tools, schemas, ledger):
    'Find a fresh confirmed route from a shared input to an ambiguous slot.'
    if memory['format'] != CONTRAST_BINDINGS:
        return None
    visible = {row['tool_version']: row['name'] for row in schemas}
    calls = {}
    for call in ledger:
        calls.setdefault(call['tool_version'], []).append(call)
    for target, name in visible.items():
        confirmed = memory['targets'].get(target, ())
        if not confirmed:
            continue
        spec = tools[target]
        contract = function_schema(spec['code'], spec['name'])
        for field in contract['required']:
            links = {(source, path) for source, path, slot in confirmed if slot == field}
            for source, path, slot, rival in memory['proposals'].get(target, ()):
                if slot == field:
                    links.update(((source, path), (rival, path)))
            seen = []
            for source, path in sorted(links):
                for call in calls.get(source, ()):
                    if not call['success'] or not call['result_available']:
                        continue
                    try:
                        value = _pointer(call['result'], path)
                    except ModelToolInputError:
                        continue
                    if _literal(value) and _fits(value, contract['properties'][field]):
                        seen.append((call, value))
            if len(seen) != 2 or seen[0][0]['tool_version'] == seen[1][0]['tool_version']:
                continue
            if operands(memory, tools, [dict(name=name, tool_version=target)], ledger, allow_proposals=True, slot=field):
                continue
            (left, left_value), (right, right_value) = seen
            if type(left_value) is not type(right_value):
                continue
            values = sorted({canonical_hash(value) for _, value in seen})
            common = {key: value for key, value in left['arguments'].items() if key in right['arguments'] and _literal(value)
                and canonical_hash(value) == canonical_hash(right['arguments'][key]) and canonical_hash(value) not in values}
            routes = []
            for source, path, slot in confirmed:
                if slot != field or source == target or source not in visible or source in calls:
                    continue
                tool = tools[source]
                if tool['side_effects'].strip().casefold() not in ('none', 'pure', 'read-only',
                        'isolated computation; no host filesystem or network access'):
                    continue
                required = function_schema(tool['code'], tool['name'])
                if not required['required'] or not all(key in common and _fits(common[key], required['properties'][key])
                        for key in required['required']):
                    continue
                arguments = {key: common[key] for key in required['required']}
                if len(str(arguments).encode('utf-8')) > 512:
                    continue
                routes.append(dict(tool=visible[source], version=source, path=path, arguments=arguments))
            if len(routes) == 1:
                return dict(routes[0], consumer=target, consumer_name=name, argument=field,
                    values=values, value_type=type(left_value).__name__)
    return None
def lookup_reference(plan, receipts, tools, schemas):
    'Read only a verified result of the recommended next isolated call.'
    if len(receipts) != 1 or not any(row['tool_version'] == plan['consumer'] and row['name'] == plan['consumer_name']
            for row in schemas):
        return None
    call = receipts[0]
    if not call['success'] or not call['result_available']:
        return None
    try:
        value = _pointer(call['result'], plan['path'])
    except ModelToolInputError:
        return None
    spec = tools[plan['consumer']]
    slot = function_schema(spec['code'], spec['name'])['properties'][plan['argument']]
    if type(value).__name__ != plan['value_type'] or not _literal(value) or not _fits(value, slot):
        return None
    digest = canonical_hash(value)
    qualifies = digest not in plan['values'] if len(plan['values']) == 1 else digest in plan['values']
    if not qualifies or any(digest == item for _, item in _fields(call['arguments'], arrays=True)):
        return None
    return dict(tool=plan['consumer_name'], argument=plan['argument'],
        value={REFERENCE: dict(call_id=call['call_id'], path=plan['path'])})
def lookup_result(case, calls, consumers):
    'Score the reviewed slot and evaluate the independent consumer predicate.'
    target = case['consumer']
    matching = [call for call in calls if call['tool_version'] == target['tool_version']]
    if len(matching) < target['occurrence']:
        return 'not_reached', 'unscored'
    call = matching[target['occurrence']-1]
    if call['call_id'] not in consumers:
        return 'not_reached', 'unscored'
    field = target['argument']
    untouched = {key: value for key, value in call['arguments'].items() if key != field}
    if field not in call['arguments'] or canonical_hash(untouched) != case['decision']['other_arguments_sha256']:
        return 'decision_changed', 'unscored'
    value = canonical_hash(call['arguments'][field])
    slot = 'correct' if value == case['verified_values']['correct'] else 'wrong' if value == case['verified_values']['decoy'] else 'other'
    if not call['success']:
        return slot, 'execution_failed'
    if not call['result_available']:
        return slot, 'unavailable'
    oracle = case['oracle']
    try:
        matched = canonical_hash(_pointer(call['result'], oracle['path'])) == canonical_hash(oracle['equals'])
    except ModelToolInputError:
        matched = False
    return slot, 'passed' if matched else 'failed'
def reference_parameters(parameters):
    'Expose the shared reference syntax without weakening resolved validation.'
    reference = {"type": "object", "properties": {REFERENCE: {"type": "object", "properties": {
        "call_id": {"type": "string"}, "path": {"type": "string"}},
        "required": ["call_id", "path"], "additionalProperties": False}},
        "required": [REFERENCE], "additionalProperties": False}
    result = deepcopy(parameters)
    result["properties"] = {name: {"anyOf": [schema, deepcopy(reference)]}
                            for name, schema in result.get("properties", {}).items()}
    return result

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
