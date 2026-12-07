# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Explicit, episode-local dataflow receipts, never value-equality guesswork.'
from __future__ import annotations
from copy import deepcopy
import re
from control.isolation import ModelToolInputError, canonical_hash, finite_inputs, function_schema
from control.contracts import _schema_check
FORMAT = "searl_explicit_dataflow_v1"
BINDINGS = 'evocond_operand_memory_v3'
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
def operand_observations(ledger, tools, *, infer=False):
    'Read explicit transfers and unique literal candidates from a successful episode.'
    known, contracts, links = {}, {}, set()
    available, candidates = {}, set()
    for target in ledger:
        validate_record(target)
        if target['call_id'] in known:
            raise ValueError('Duplicate operand call identity')
        version = target['tool_version']
        if target['success'] and version in tools and (target['bindings'] or available):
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
            if infer:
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
                        candidates.add(((version, source, path, field), value_hash))
        known[target['call_id']] = target
        if infer and target['success'] and target['result_available'] and version in tools:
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
def validate_operands(memory, tools):
    if not isinstance(memory, dict) or memory.get('format') not in (BINDINGS, LEGACY_BINDINGS, EXPOSED_BINDINGS):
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
                if (not isinstance(row, list) or len(row) != (4 if table == 'pending' else 3)
                        or any(not isinstance(value, str) for value in row[:3])):
                    raise ValueError('Malformed operand link')
                source, path, field = row[:3]
                key = (target, source, path, field)
                if (source not in tools or len(path) > 1024 or (path and not path.startswith('/'))
                        or re.search(r'~(?![01])', path) or not field.isidentifier() or len(field) > 128 or key in seen):
                    raise ValueError('Invalid or duplicate operand link')
                if table == 'pending':
                    support = row[3]
                    if (not isinstance(support, list) or not 1 <= len(support) <= 2
                            or any(not isinstance(pair, list) or len(pair) != 2 or
                                any(not isinstance(value, str) or VERSION.fullmatch(value) is None for value in pair)
                                for pair in support)):
                        raise ValueError('Malformed pending operand witnesses')
                    if len(support) == 2:
                        (base, value), (other_base, other_value) = support
                        if (base == other_base) == (value == other_value):
                            raise ValueError('Pending witnesses must share exactly one coordinate')
                seen.add(key)
def new_operands():
    return dict(format=BINDINGS, targets={}, proposals={}, pending={})
def operand_proposals(memory):
    if memory['format'] == BINDINGS:
        return memory['proposals']
    proposals = memory.get('proposals', {})
    return {target: [*proposals.get(target, ()), *memory['targets'].get(target, ())]
            for target in sorted(proposals.keys() | memory['targets'].keys())}
def _links(table):
    return {(target, *row) for target, rows in table.items() for row in rows}
def operand_witnesses(memory):
    return {(target, source, path, field): tuple(tuple(pair) for pair in support)
        for target, rows in memory.get('pending', {}).items() for source, path, field, support in rows}
def _remember(table, links, limit):
    table = deepcopy(table)
    for target, source, path, field in sorted(set(links)):
        link = [source, path, field]
        existing = table.get(target, [])
        table[target] = ([item for item in existing if item != link]+[link])[-limit:]
    return table
def publish_operands(memory, explicit, witnesses, limit):
    targets = memory['targets'] if memory['format'] == BINDINGS else {}
    previous_proposals = operand_proposals(memory)
    known, proposed = _links(targets), _links(previous_proposals)
    result = new_operands()
    result['targets'] = _remember(targets, explicit, limit)
    confirmed = _links(result['targets'])
    proposals = {link for link, support in witnesses.items() if support is None}-known-proposed-explicit
    unused = {target: [row for row in rows if (target, *row) not in explicit]
              for target, rows in previous_proposals.items()}
    result['proposals'] = _remember({target: rows[-limit:] for target, rows in unused.items() if rows},
        proposals, limit)
    retained_proposals = _links(result['proposals'])
    active = confirmed | retained_proposals | explicit
    for (target, source, path, field), support in witnesses.items():
        if support is not None and (target, source, path, field) not in active:
            result['pending'].setdefault(target, []).append([source, path, field, [list(pair) for pair in support]])
    result['pending'] = {target: rows[-limit:] for target, rows in result['pending'].items()}
    report = dict(new_literal_proposals=len(proposals & retained_proposals),
        new_confirmed_links=len(confirmed-known), confirmed_proposals=len(confirmed & proposed),
        proposals=len(retained_proposals), pending=sum(map(len, result['pending'].values())))
    return result, report
OPERAND_PROBE_FORMAT = 'evocond_operand_probe_v1'
OPERAND_PROBE_MODES = ('withheld', 'confirmed', 'deployed')
def operand_probe(value):
    controls = ('checkpoint_sha256', 'dataset_sha256', 'protocol_sha256', 'source_sha256', 'environment_sha256')
    if (not isinstance(value, dict) or set(value) != {'format', 'mode', 'split', *controls}
            or value['format'] != OPERAND_PROBE_FORMAT or value['mode'] not in OPERAND_PROBE_MODES
            or value['split'] not in ('validation', 'test')
            or any(not isinstance(value[key], str) or not re.fullmatch('[a-f0-9]{64}', value[key])
                   for key in controls)):
        raise ValueError('Invalid frozen operand probe controls')
    return dict(value)
def operands(memory, tools, schemas, ledger, *, allow_proposals=False):
    'Offer one unambiguous live operand per visible tool.'
    available = {}
    for call in ledger:
        if call['success'] and call['result_available'] and call['tool_version'] in tools:
            available.setdefault(call['tool_version'], []).append(call)
    tables = [(memory['targets'], False)] if memory['format'] == BINDINGS else []
    if allow_proposals:
        tables.append((operand_proposals(memory), True))
    hints = []
    for tool in schemas:
        target = tool['tool_version']
        if not any(target in table for table, _ in tables):
            continue
        spec = tools[target]
        schema = function_schema(spec['code'], spec['name'])
        blocked = set()
        for table, provisional in tables:
            choices = {}
            for version, path, field in table.get(target, ()):
                if field not in schema['required'] or field in blocked:
                    continue
                for call in available.get(version, ()):
                    try:
                        value = _pointer(call['result'], path)
                    except ModelToolInputError:
                        continue
                    if not _fits(value, schema['properties'][field]):
                        continue
                    key = canonical_hash(value)
                    if provisional and any(key == item for _, item in _fields(call['arguments'], arrays=True)):
                        continue
                    choices.setdefault(field, {})[key] = {'call_id': call['call_id'], 'path': path}
            field = next((field for field in schema['required'] if len(choices.get(field, ())) == 1), None)
            if field is not None:
                hint = dict(tool=tool['name'], argument=field, value={REFERENCE: next(iter(choices[field].values()))})
                if provisional:
                    hint['status'] = 'proposed'
                hints.append(hint)
                break
            blocked.update(choices)
    return hints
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
