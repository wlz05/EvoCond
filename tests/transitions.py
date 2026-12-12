# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'CPU tests of explicit data dependencies; no tool execution or model calls.'
from copy import deepcopy
import unittest
from control import evidence
from control.isolation import ModelToolInputError, canonical_hash
from control.evidence import (EXPOSED_BINDINGS, LEGACY_BINDINGS, REFERENCE, call_record, collect_contrasts, collect_operands, new_operands,
    operand_observations, operand_witnesses, operands, publish_operands, reference_parameters,
    resolve_arguments, transition_feedback, validate_operands, validate_record)
def reference(call_id="call1", path="/value"):
    return {REFERENCE: {"call_id": call_id, "path": path}}
def source(**kwargs):
    return call_record("call1", "producer", "a"*64, kwargs.get("success", True),
                       {"seed": 7}, kwargs.get("result", {"value": 7}))
class TransitionTests(unittest.TestCase):
    def test_resolve_exact_pointer_and_record_actual_arguments(self):
        first = source()
        inputs, bindings = resolve_arguments({"x": reference()}, [first])
        self.assertEqual(inputs, {"x": 7})
        second = call_record("call2", "consumer", "b"*64, True, inputs, 14, bindings)
        self.assertEqual(transition_feedback(first, second), "verified")
        self.assertEqual(bindings[0]["source_record_sha256"], first["sha256"])
    def test_equal_values_without_reference_are_not_dependency_evidence(self):
        first = source()
        for value in (7, True, None, "", 0):
            first = source(result={"value": value})
            second = call_record("call2", "consumer", "b"*64, True, {"x": value}, value)
            self.assertEqual(transition_feedback(first, second), "unknown")
    def test_cross_episode_unknown_failed_or_future_call_is_rejected(self):
        for ledger, ref in (([], reference()), ([source()], reference("future")),
                            ([source(success=False)], reference())):
            with self.subTest(ledger=bool(ledger), ref=ref), self.assertRaises(ModelToolInputError):
                resolve_arguments({"x": ref}, ledger)
    def test_nested_arrays_and_json_pointer_escapes(self):
        first = source(result={"a/b": {"~key": [False, {"n": 9}]}})
        arguments = {"nested": [reference(path="/a~1b/~0key/1/n")]}
        resolved, bindings = resolve_arguments(arguments, [first])
        self.assertEqual(resolved, {"nested": [9]})
        self.assertEqual(bindings[0]["target_path"], "/nested/0")
        second = call_record("call2", "consumer", "b"*64, True, resolved, None, bindings)
        self.assertEqual(transition_feedback(first, second), "verified")
    def test_whole_result_reference(self):
        first = source(result=[1, 2, 3])
        resolved, _ = resolve_arguments({"x": reference(path="")}, [first])
        self.assertEqual(resolved, {"x": [1, 2, 3]})
    def test_nonreferenceable_call_keeps_sequence_without_fabricating_null_result(self):
        unavailable = call_record("call1", "producer", "a"*64, True, {}, None, result_available=False)
        with self.assertRaises(ModelToolInputError):
            resolve_arguments({"x": reference(path="")}, [unavailable])
        genuine_null = call_record("call1", "producer", "a"*64, True, {}, None)
        self.assertEqual(resolve_arguments({"x": reference(path="")}, [genuine_null])[0], {"x": None})
    def test_malformed_references_do_not_downgrade_to_literal_objects(self):
        invalid = [None, {}, {"call_id": "call1"}, {"call_id": ["call1"], "path": ""},
                   {"call_id": "call1", "path": "value"}, {"call_id": "call1", "path": "/~2"},
                   {"call_id": "call1", "path": "/missing"}]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ModelToolInputError):
                resolve_arguments({"x": {REFERENCE: item}}, [source()])
        with self.assertRaises(ModelToolInputError):
            resolve_arguments({"x": {**reference(), "literal": 2}}, [source()])
    def test_duplicate_or_tampered_ledger_is_fatal_not_model_failure(self):
        first = source()
        corrupt = deepcopy(first)
        corrupt["result"]["value"] = 100
        for ledger in ([first, first], [corrupt]):
            with self.assertRaises(ValueError) as caught:
                resolve_arguments({"x": reference()}, ledger)
            self.assertNotIsInstance(caught.exception, ModelToolInputError)
    def test_target_failure_has_direct_dataflow_but_unrelated_failure_does_not(self):
        first = source()
        resolved, bindings = resolve_arguments({"x": reference()}, [first])
        target = call_record("call2", "consumer", "b"*64, False, resolved, None, bindings)
        self.assertEqual(transition_feedback(first, target), "failed")
        unrelated = call_record("call2", "consumer", "b"*64, False, {"x": 7}, None)
        self.assertEqual(transition_feedback(first, unrelated), "unknown")
    def test_wrong_source_version_or_executed_value_is_fatal(self):
        first = source()
        args, bindings = resolve_arguments({"x": reference()}, [first])
        for changed in ({**bindings[0], "source_tool_version": "c"*64},
                        {**bindings[0], "value_sha256": canonical_hash(999)}):
            target = call_record("call2", "consumer", "b"*64, True, args, 14, [changed])
            with self.assertRaises(ValueError):
                transition_feedback(first, target)
        target = call_record("call2", "consumer", "b"*64, True, {"x": 999}, 14, bindings)
        with self.assertRaises(ValueError):
            transition_feedback(first, target)
    def test_builtin_results_are_usable_but_not_versioned_edge_credit(self):
        first = call_record("call1", "search", None, True, {"query": "facts"}, {"value": 7})
        args, bindings = resolve_arguments({"x": reference()}, [first])
        target = call_record("call2", "consumer", "b"*64, True, args, 14, bindings)
        self.assertEqual(transition_feedback(first, target), "unknown")
    def test_schema_advertises_references_without_mutating_original(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
        advertised = reference_parameters(schema)
        self.assertEqual(schema["properties"]["x"], {"type": "integer"})
        self.assertEqual(advertised["properties"]["x"]["anyOf"][0], {"type": "integer"})
        self.assertIn(REFERENCE, advertised["properties"]["x"]["anyOf"][1]["properties"])
    def test_operand_link_survives_an_intervening_call_and_uses_the_live_value(self):
        tools = {'a'*64: {}, 'b'*64: dict(name='consumer', code='def consumer(x: int):\n    return x')}
        first = source()
        unrelated = call_record('other', 'unrelated', None, True, {}, {'value': 7})
        args, bindings = resolve_arguments({'x': reference()}, [first, unrelated])
        target = call_record('target', 'consumer', 'b'*64, True, args, 14, bindings)
        links, _ = operand_observations([first, unrelated, target], tools)
        self.assertEqual(links, operand_observations([first, target], tools)[0])
        memory, _ = publish_operands(new_operands(), set(links), {}, 4)
        validate_operands(memory, tools)
        self.assertEqual(memory['targets'], {'b'*64: [['a'*64, '/value', 'x']]})
        literal = call_record('target', 'consumer', 'b'*64, True, args, 14)
        self.assertEqual(operand_observations([first, literal], tools), ([], []))
        live = call_record('live', 'producer', 'a'*64, True, {}, {'value': 91})
        visible = [dict(name='consumer_alias', tool_version='b'*64)]
        hints = operands(memory, tools, visible, [live])
        self.assertEqual(hints, [dict(tool='consumer_alias', argument='x', value=reference('live'))])
        self.assertEqual(resolve_arguments({'x': hints[0]['value']}, [live])[0]['x'], 91)
        self.assertEqual(operands(memory, tools, visible, []), [])
        self.assertEqual(operands(memory, tools, [], [live]), [])
        self.assertEqual(operands(memory, tools, visible, [first, live]), [])
        repeat = call_record('repeat', 'producer', 'a'*64, True, {}, first['result'])
        self.assertEqual(operands(memory, tools, visible, [first, repeat]), [])
        wrong = call_record('wrong', 'producer', 'a'*64, True, {}, {'value': True})
        self.assertEqual(operands(memory, tools, visible, [wrong]), [])

    def test_literals_need_independent_questions_and_distinct_values(self):
        tools = {'a'*64: {}, 'b'*64: dict(name='consumer', code='def consumer(x: int):\n    return x')}
        def observation(value, producer=None):
            first = producer if producer is not None else source(result={'value': value})
            target = call_record('target', 'consumer', 'b'*64, True, {'x': value}, None)
            direct, candidates = operand_observations([first, target], tools, infer=True)
            self.assertEqual(direct, [])
            return candidates
        first, second = observation(17), observation(42)
        link = ('b'*64, 'a'*64, '/value', 'x')
        self.assertEqual([item[0] for item in first], [link])
        for base, last in (('q1', second), ('q2', first)):
            window = {}
            collect_operands(window, first, 'q1')
            collect_operands(window, last, base)
            self.assertIsNotNone(window[link])
        window = {}
        collect_operands(window, first, 'q1')
        collect_operands(window, second, 'q1')
        collect_operands(window, first, 'q2')
        self.assertIsNone(window[link])
        self.assertEqual(observation(17, source(result={'primary': 17, 'backup': 17})), [])
        self.assertEqual(observation(17, source(result={'ranked': [17]})), [])
        self.assertEqual(observation(True), [])
        late = call_record('target', 'consumer', 'b'*64, True, {'x': 17}, None)
        self.assertEqual(operand_observations([late, source(result={'value': 17})], tools, infer=True), ([], []))

    def test_shared_input_can_propose_a_link_but_cannot_confirm_it(self):
        tools = {'a'*64: {}, 'b'*64: dict(name='consumer', code='def consumer(x: int):\n    return x')}
        visible = [dict(name='consumer', tool_version='b'*64)]
        memory = new_operands()
        for base, value in (('c'*64, 17), ('d'*64, 42)):
            first = call_record('first', 'producer', 'a'*64, True, {'common': value-1}, {'value': value})
            target = call_record('target', 'consumer', 'b'*64, True, {'x': value}, None)
            direct, candidates = operand_observations([first, target], tools, infer=True)
            self.assertEqual(direct, [])
            self.assertEqual(len(candidates), 1)
            pending = operand_witnesses(memory)
            collect_operands(pending, candidates, base)
            memory, _ = publish_operands(memory, set(), pending, 4)
            validate_operands(memory, tools)
        self.assertEqual(memory['targets'], {})
        self.assertEqual(memory['pending'], {})
        self.assertEqual(operands(memory, tools, visible, [first]), [])
        hint, = operands(memory, tools, visible, [first], allow_proposals=True)
        self.assertEqual(hint['status'], 'proposed')
        args, transfers = resolve_arguments({'x': hint['value']}, [first])
        self.assertEqual(args, {'x': 42})
        changed = call_record('first', 'producer', 'a'*64, True, first['arguments'], {'value': 43})
        self.assertEqual(resolve_arguments({'x': hint['value']}, [changed])[0], {'x': 43})
        self.assertEqual(resolve_arguments({'x': 42}, [changed])[0], {'x': 42})
        actual = call_record('target', 'consumer', 'b'*64, True, args, None, transfers)
        direct, candidates = operand_observations([first, actual], tools, infer=True)
        self.assertEqual(candidates, [])
        memory, report = publish_operands(memory, set(direct), {}, 4)
        validate_operands(memory, tools)
        self.assertEqual(report['confirmed_proposals'], 1)
        self.assertEqual(memory['proposals'], {})
        self.assertEqual(operands(memory, tools, visible, [first]), [dict(tool='consumer', argument='x', value=hint['value'])])

    def test_echoes_are_excluded_and_legacy_links_are_proposals(self):
        tools = {'a'*64: {}, 'b'*64: dict(name='consumer', code='def consumer(x: int):\n    return x')}
        record = call_record('first', 'producer', 'a'*64, True, {'common': [17]}, {'value': 17})
        target = call_record('target', 'consumer', 'b'*64, True, {'x': 17}, None)
        self.assertEqual(operand_observations([record, target], tools, infer=True), ([], []))
        legacy = dict(format=LEGACY_BINDINGS, targets={'b'*64: [['a'*64, '/value', 'x']]})
        validate_operands(legacy, tools)
        visible = [dict(name='consumer', tool_version='b'*64)]
        self.assertEqual(operands(legacy, tools, visible, [record], allow_proposals=True), [])
        non_echo = source(result={'value': 17})
        self.assertEqual(operands(legacy, tools, visible, [non_echo]), [])
        hint, = operands(legacy, tools, visible, [non_echo], allow_proposals=True)
        self.assertEqual(hint['status'], 'proposed')
        memory, _ = publish_operands(legacy, set(), {}, 4)
        validate_operands(memory, tools)
        self.assertEqual(memory['targets'], {})
        self.assertEqual(memory['proposals'], legacy['targets'])

    def test_pending_witnesses_are_bounded_per_target(self):
        links = [('b'*64, 'a'*64, f'/field{i}', 'x') for i in range(3)]
        pending = {}
        collect_operands(pending, [(link, 'c'*64) for link in links], 'd'*64)
        memory, report = publish_operands(new_operands(), set(), pending, 2)
        self.assertEqual(list(operand_witnesses(memory)), links[1:])
        self.assertEqual(report['pending'], 2)
    def test_contrast_requires_distinct_questions_and_predecision_rivals(self):
        first, rival, target = 'a'*64, 'b'*64, 'c'*64
        base, later = 'd'*64, 'e'*64
        tools = {first: {}, rival: {}, target: dict(name='consume', code='def consume(x: int):\n    return x')}
        visible = [dict(name='consume', tool_version=target)]
        def ledger(value, alternative):
            return [call_record('one', 'first', first, True, {'requested': value-1}, {'value': value}),
                call_record('two', 'rival', rival, True, {'requested': value-1}, {'value': alternative}),
                call_record('end', 'consume', target, True, {'x': value}, None)]
        aliases, repeated, split = ledger(17, 17), ledger(42, 42), ledger(42, 37)
        key = (target, first, '/value', 'x', rival)
        def candidates(calls, frontier):
            return operand_observations(calls, tools, infer=True, frontiers={2: frontier})[1]
        self.assertEqual(candidates(split, 1), [])
        self.assertEqual(candidates(split, 2), [(key, 'separated')])
        matched = set()
        operand_observations(split, tools, infer=True, frontiers={2: 2}, recurrence=matched)
        self.assertEqual(matched, {(key[:4], canonical_hash(42))})
        matched.clear()
        operand_observations(aliases, tools, infer=True, frontiers={2: 2}, recurrence=matched)
        self.assertEqual(matched, set())
        memory = new_operands(contrast=True)
        pending = {}
        collect_contrasts(pending, candidates(aliases, 2), base)
        collect_contrasts(pending, candidates(repeated, 2), later)
        checkpoint, _ = publish_operands(memory, set(), pending, 4)
        validate_operands(checkpoint, tools)
        self.assertEqual(checkpoint['proposals'], {})
        pending = operand_witnesses(checkpoint)
        collect_contrasts(pending, candidates(split, 2), base)
        self.assertIsNotNone(pending[key])
        collect_contrasts(pending, candidates(split, 2), later)
        checkpoint, _ = publish_operands(checkpoint, set(), pending, 4)
        validate_operands(checkpoint, tools)
        self.assertEqual(checkpoint['proposals'], {target: [[first, '/value', 'x', rival]]})
        self.assertEqual(operands(checkpoint, tools, visible, aliases[:2], allow_proposals=True), [])
        self.assertEqual(operands(checkpoint, tools, visible, split[:1], allow_proposals=True), [])
        hint, = operands(checkpoint, tools, visible, split[:2], allow_proposals=True)
        self.assertEqual(hint['value'], reference('one'))

    def test_rule_table_covers_every_two_source_history(self):
        for subset in range(16):
            codes = [code for code in range(4) if subset & (1 << code)]
            by_order = [{code%2 for code in codes if code//2 == order} for order in range(2)]
            winners = {code%2 for code in codes}
            fixed = next(iter(winners)) if len(winners) == 1 else None
            expected = [next(iter(cell)) if len(cell) == 1 else None for cell in by_order]
            if any(len(cell) > 1 for cell in by_order):
                expected = [None, None]
            self.assertEqual(evidence.order_predictions(codes), ([fixed, fixed], expected))
    def test_order_transfer_uses_only_prior_and_independent_questions(self):
        left, right, target = ('a'*64, 'b'*64, 'c'*64)
        tools = {left: {}, right: {}, target: dict(name='consume', code='def consume(x: int):\n    return x')}
        schemas = [dict(name='consume', tool_version=target)]
        a = call_record('z', 'left', left, True, {'id': 3}, {'value': 11})
        b = call_record('a', 'right', right, True, {'id': 3}, {'value': 13})
        pool = {}
        def observe(prefix, value, base, frontier=2):
            end = call_record('end', 'consume', target, True, {'x': value}, value)
            orders = {}
            _, candidates = operand_observations([*prefix, end], tools, orders=orders, frontiers={2: frontier})
            evidence.record_witnesses(pool, candidates, base, orders)
            evidence.validate_witness_pool(pool)
        def hints(arm, prefix):
            banks, _ = evidence.fit_role_banks(new_operands(contrast=True), pool, 8, arms=evidence.ORDER_ARMS)
            return [row['value'][REFERENCE]['call_id'] for row in operands(banks[arm], tools, schemas, prefix, allow_proposals=True)]
        observe([a, b], 13, 'd'*64, frontier=1)
        self.assertEqual(pool, {})
        observe([a, b], 13, 'd'*64)
        observe([a, b], 13, 'd'*64)
        self.assertEqual(hints('consensus', [a, b]), [])
        observe([a, b], 13, 'e'*64)
        self.assertEqual(hints('consensus', [a, b]), ['a'])
        self.assertEqual(hints('consensus', [b, a]), [])
        self.assertEqual(hints('pooled', [b, a]), [])
        self.assertEqual(hints('identity', [b, a]), ['a'])
        observe([b, a], 11, 'f'*64)
        self.assertEqual(hints('consensus', [b, a]), ['z'])
        self.assertEqual(hints('localized', [b, a]), ['z'])
        self.assertEqual(hints('conditional', [b, a]), [])
        self.assertEqual(hints('pooled', [b, a]), [])
        self.assertEqual(hints('identity', [a, b]), [])
        duplicate = call_record('again', 'right', right, True, {'id': 9}, {'value': 21})
        self.assertEqual(hints('consensus', [a, b, duplicate]), [])
        observe([a, b], 11, 'f'*64)
        self.assertEqual(hints('consensus', [b, a]), [])
        self.assertEqual(hints('localized', [b, a]), ['z'])
        self.assertEqual(hints('conditional', [b, a]), [])
        observe([b, a], 11, '1'*64)
        self.assertEqual(hints('conditional', [b, a]), ['z'])
        self.assertEqual(hints('conditional', [a, b]), [])
        corrupt = deepcopy(pool)
        next(iter(corrupt.values()))['orders'].clear()
        with self.assertRaises(ValueError):
            evidence.validate_witness_pool(corrupt)
    def test_agreement_pooling_requires_both_orders_and_distinct_questions(self):
        left, right, target = ('a'*64, 'b'*64, 'c'*64)
        link = (target, left, '/value', 'x', right)
        reversed_link = (target, right, '/value', 'x', left)
        pool = {}
        arms = evidence.ORDER_ARMS
        def rules(arm):
            banks, _ = evidence.fit_role_banks(new_operands(contrast=True), pool, 8, arms=arms)
            return [row[-2:] for row in banks[arm]['role_rules'].get(target, ())]
        evidence.record_witnesses(pool, [(link, 'separated')], 'd'*64, {link: {left, right}})
        self.assertEqual(rules('pooled'), [])
        evidence.record_witnesses(pool, [(link, 'separated')], 'e'*64, {link: {left}})
        self.assertEqual(rules('conditional'), [[0, None]])
        self.assertEqual(rules('pooled'), [[0, 0]])
        evidence.record_witnesses(pool, [(reversed_link, 'separated')], 'f'*64, {reversed_link: {right}})
        self.assertEqual(rules('pooled'), [[0, None]])
    def test_complementary_aliases_identify_a_live_source_across_questions(self):
        a, b, c, target = (char*64 for char in 'abcd')
        tools = {a: {}, b: {}, c: {}, target: dict(name='consume', code='def consume(x: int):\n    return x')}
        schemas = [dict(name='consume', tool_version=target)]
        matches = {}
        def prefix(values):
            return [call_record(name, name, version, True, {'key': 1}, {'value': value})
                for name, version, value in zip('abc', (a, b, c), values, strict=True)]
        def observe(base, values, argument, frontier=3):
            last = call_record('end', 'consume', target, True, {'x': argument}, argument)
            operand_observations([*prefix(values), last], tools, frontiers={3: frontier}, matches=(matches, base*64))
        def choose(calls, arm='intersection'):
            banks, _ = evidence.fit_match_banks(new_operands(contrast=True), matches, 8)
            hints = operands(banks[arm], tools, schemas, calls, allow_proposals=True)
            return [item['value'][REFERENCE]['call_id'] for item in hints]
        live = prefix([31, 32, 33])
        observe('1', [9, 9, 9], 9)
        observe('1', [7, 7, 9], 7, frontier=2)
        observe('1', [7, 7, 1], 7)
        self.assertEqual(matches, {})
        observe('1', [7, 7, 9], 7)
        observe('1', [7, 7, 9], 7)
        self.assertEqual(choose(live), [])
        observe('2', [12, 10, 12], 12)
        self.assertEqual(choose(live), ['a'])
        self.assertEqual(choose(live, 'singleton'), [])
        self.assertEqual(choose(live[::-1]), [])
        self.assertEqual(choose(live[:2]), [])
        self.assertEqual(choose(prefix([31, 31, 33])), [])
        duplicate = call_record('again', 'b', b, True, {}, {'value': 41})
        self.assertEqual(choose([*live, duplicate]), [])
        unseen = call_record('new', 'other', 'e'*64, True, {}, {'value': 41})
        self.assertEqual(choose([*live, unseen]), [])
        shifted = {}
        last = call_record('end', 'consume', target, True, {'x': 31}, 31)
        operand_observations([*live, unseen, last], tools, frontiers={4: 4}, matches=(shifted, '4'*64))
        self.assertEqual(next(iter(shifted.values()))['family'][-1], [a, b, c, 'e'*64])
        invalid = deepcopy(matches)
        next(iter(invalid.values()))['questions']['1'*64][0] = 8
        with self.assertRaises(ValueError):
            evidence.validate_match_pool(invalid)
        observe('3', [16, 18, 18], 18)
        self.assertEqual(choose(live), [])
    def test_match_support_distinguishes_single_questions_and_singleton_calls(self):
        a, b, c, target = (char*64 for char in 'abcd')
        family = [target, '/id', 'x', 'int', [a, b, c]]
        questions = {'0'*64: [1, 7]}
        matches = {canonical_hash(family): dict(family=family, questions=questions)}
        def winners():
            banks, counts = evidence.fit_match_banks(new_operands(contrast=True), matches, 8)
            return [rows[4] for bank in banks.values() for rows in bank['match_rules'].get(target, ())], counts
        self.assertEqual(winners()[0], [])
        questions['1'*64] = [3, 7]
        self.assertEqual(winners()[0], [None, a, a])
        self.assertEqual(winners()[1]['by_evidence']['within_question'], 1)
        questions.update({'2'*64: [1, 1], '3'*64: [1, 1]})
        self.assertEqual(winners()[0], [a, a, a])
        questions['4'*64] = [6, 7]
        self.assertEqual(winners()[0], [a, a, None])
    def test_joint_survivor_agrees_with_frequency_unless_evidence_conflicts(self):
        a, b, c, target = (char*64 for char in 'abcd')
        family = [target, '/id', 'x', 'int', [a, b, c]]
        for first in range(1, 7):
            for second in range(1, 7):
                masks = (first, second, second)
                questions = {str(i)*64: [m, m if m.bit_count() == 1 else 7] for i, m in enumerate(masks)}
                pool = {canonical_hash(family): dict(family=family, questions=questions)}
                banks, _ = evidence.fit_match_banks(new_operands(contrast=True), pool, 1)
                winner, frequency = (banks[arm]['match_rules'][target][0][4] for arm in ('intersection', 'frequency'))
                common = first & second
                self.assertEqual(winner, {1: a, 2: b, 4: c}.get(common))
                if common:
                    self.assertEqual(winner, frequency)
    def test_previous_confirmation_without_exposure_receipt_is_a_proposal(self):
        tools = {'a'*64: {}, 'b'*64: dict(name='consumer', code='def consumer(x: int):\n    return x')}
        previous = dict(format=EXPOSED_BINDINGS, targets={'b'*64: [['a'*64, '/value', 'x']]}, proposals={},
            pending={'b'*64: [['a'*64, '/count', 'x', [['c'*64, 'd'*64]]]]})
        validate_operands(previous, tools)
        visible = [dict(name='consumer', tool_version='b'*64)]
        first = source(result={'value': 17})
        self.assertEqual(operands(previous, tools, visible, [first]), [])
        self.assertEqual(operands(previous, tools, visible, [first], allow_proposals=True)[0]['status'], 'proposed')
        migrated, _ = publish_operands(previous, set(), operand_witnesses(previous), 4)
        validate_operands(migrated, tools)
        self.assertEqual(migrated['targets'], {})
        self.assertEqual(migrated['proposals'], previous['targets'])
        self.assertEqual(migrated['pending'], previous['pending'])
if __name__ == "__main__":
    unittest.main()

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
