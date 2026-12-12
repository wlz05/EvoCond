# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Contract/mechanism fixtures only; not observed benchmark improvements.'
import ast
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from control.binding import prepare, apply_rewrites, response_loss_mask
from control.runtime import Runtime, execution_context_fingerprint, schemas
from control.evidence import REFERENCE, SOURCE_TRACE_FORMAT, call_record, source_anchor
from tests import runtimes as fixture
from tests.checkout import official_root
import binding as audit_script
import ablation as ablations
import experiment as experiment
import bootstrap as bootstrap
TOOLS = [{'name': 'choose', 'parameters': {'type': 'object', 'required': ['tier'],
          'properties': {'tier': {'type': 'string', 'enum': ['budget', 'premium']}, 'limit': {'type': 'integer'}}}}]
class BindingTests(unittest.TestCase):
    def bind(self, text, args, **kwargs):
        return prepare([{'role': 'user', 'content': text}], TOOLS, 'choose', args, strategy='rebind', **kwargs)
    def test_current_literal_rebinds_wrong_value_without_mutation(self):
        raw = {'tier': 'premium', 'limit': 3}
        bound, audit = self.bind('choose.tier = "budget"', raw)
        self.assertEqual(bound, {'tier': 'budget', 'limit': 3})
        self.assertEqual(raw['tier'], 'premium')
        self.assertTrue(audit['changed'])
        self.assertEqual(audit['before']['decision'], 'conflict')
        self.assertEqual(audit['after']['decision'], 'accept')
        self.assertFalse(audit['semantic_correctness_certified'])
        self.assertEqual(audit['unverified_fields'], ['limit'])
    def test_missing_required_value_can_be_supplied_by_exact_evidence(self):
        bound, audit = self.bind('tier = "budget"', {})
        self.assertEqual(bound['tier'], 'budget')
        self.assertFalse(audit['rewrites'][0]['was_present'])
    def test_reject_control_retains_proposal_and_blocks(self):
        bound, audit = prepare([{'role': 'user', 'content': 'tier = "budget"'}], TOOLS,
                               'choose', {'tier': 'premium'}, strategy='reject')
        self.assertEqual(bound['tier'], 'premium')
        self.assertFalse(audit['changed'])
        self.assertTrue(audit['after']['blocked'])
    def test_unknown_natural_language_is_not_silently_verified_or_corrected(self):
        bound, audit = self.bind('Please make it inexpensive', {'tier': 'premium'})
        self.assertEqual(bound['tier'], 'premium')
        self.assertEqual(audit['after']['decision'], 'unknown')
        self.assertEqual(audit['covered_fields'], [])
    def test_latest_user_only_and_no_old_result_as_goal(self):
        messages = [{'role': 'user', 'content': 'tier = "premium"'},
                    {'role': 'tool', 'content': 'tier = "premium"'},
                    {'role': 'user', 'content': 'tier = "budget"'}]
        bound, audit = prepare(messages, TOOLS, 'choose', {'tier': 'premium'}, strategy='rebind')
        self.assertEqual(bound['tier'], 'budget')
        self.assertEqual(audit['rewrites'][0]['evidence']['quote'], 'tier = "budget"')
    def test_negation_history_quote_and_hypothesis_do_not_supply_values(self):
        for text in ('Previously tier = "budget"', 'Not tier = "budget"',
                     'Example tier = "budget"', 'If tier = "budget"', '`tier = "budget"`'):
            with self.subTest(text=text):
                _, audit = self.bind(text, {'tier': 'premium'})
                self.assertFalse(audit['changed'])
    def test_current_contradiction_does_not_pick_last_mention(self):
        _, audit = self.bind('tier = "budget"; tier = "premium"', {'tier': 'premium'})
        self.assertFalse(audit['changed'])
        self.assertTrue(audit['after']['blocked'])
        self.assertEqual(audit['after']['reason'], 'ambiguous_current_binding')
    def test_inequality_blocks_but_does_not_invent_a_replacement(self):
        bound, audit = self.bind('tier != "premium"', {'tier': 'premium'})
        self.assertEqual(bound['tier'], 'premium')
        self.assertFalse(audit['changed'])
        self.assertTrue(audit['after']['blocked'])
    def test_invalid_schema_value_and_unknown_field_do_not_project(self):
        for text in ('tier = "invalid"', 'absent = 5', 'limit = true', 'limit = 5kg'):
            with self.subTest(text=text):
                _, audit = self.bind(text, {'tier': 'premium'})
                self.assertFalse(audit['changed'])
    def test_scope_ambiguous_without_explicit_tool(self):
        tools = TOOLS+[{'name': 'other', 'parameters': TOOLS[0]['parameters']}]
        bound, audit = prepare([{'role': 'user', 'content': 'tier = "budget"'}], tools,
                               'choose', {'tier': 'premium'}, strategy='rebind')
        self.assertEqual(bound['tier'], 'premium')
        self.assertFalse(audit['changed'])
    def test_untrusted_alias_is_not_a_policy_authority(self):
        tools = deepcopy(TOOLS)
        tools[0]['parameters']['properties']['tier']['x-task-contract-aliases'] = [
            {'phrase': 'a low budget', 'value': 'budget'}]
        messages = [{'role': 'user', 'content': 'I need a low budget'}]
        _, unknown = prepare(messages, tools, 'choose', {'tier': 'premium'}, strategy='rebind')
        bound, trusted = prepare(messages, tools, 'choose', {'tier': 'premium'}, strategy='rebind', trusted_alias_tools=('choose',))
        self.assertFalse(unknown['changed'])
        self.assertTrue(trusted['changed'])
        self.assertEqual(bound['tier'], 'budget')
    def test_rebinding_equivariance_on_exact_constraints_and_unchanged_fields(self):
        # Engine invariant under verified goal substitutions, not a Qwen result.
        for current in ('budget', 'premium'):
            bound, _ = self.bind(f'tier = "{current}"', {'tier': 'premium', 'limit': 7})
            self.assertEqual(bound, {'tier': current, 'limit': 7})
    def test_result_refs_survive_only_on_unchanged_fields(self):
        raw = {'tier': {REFERENCE: {'call_id': 'old', 'path': ''}},
               'limit': {REFERENCE: {'call_id': 'current', 'path': ''}}}
        _, audit = self.bind('tier = "budget"', {'tier': 'premium', 'limit': 7})
        effective = apply_rewrites(raw, audit)
        self.assertEqual(effective['tier'], 'budget')
        self.assertEqual(effective['limit'], raw['limit'])
    def test_nonfinite_duplicate_and_nonobject_arguments_rejected(self):
        for args in ('{"tier":"budget","tier":"premium"}', {'limit': float('nan')}, []):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.bind('tier = "budget"', args)
    def test_credit_mask_keeps_plan_and_later_native_action(self):
        self.assertEqual(response_loss_mask([[1], [2], [3, 4], [5], [6]], [2]), [1, 0, 0, 0, 0, 1])
        for turns in ([0], [1], [6], [True], [2, 2]):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                response_loss_mask([[1], [2], [3]], turns)
class BindingRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.RuntimeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
    def runtime(self):
        config = {**self.fixture.config, 'binding_strategy': 'rebind', 'root': str(self.fixture.root/'rebind'),
                  'registry_path': str(self.fixture.root/'rebind/registry.json')}
        dispatcher = fixture.dispatcher_class()(config['registry_path'], fixture.Backend())
        runtime = Runtime(config, dispatcher)
        dispatcher.create(self.fixture.tool(), {'x': 1, 'y': 2}, task_id='setup')
        actor = SimpleNamespace(method_runtime=runtime, tool_manager=SimpleNamespace(functions=[]),
                                graphrag_engine=None, mcps={})
        return runtime, actor
    def test_actual_dispatch_uses_rebound_arguments_and_mask(self):
        runtime, actor = self.runtime()
        identity = runtime.begin('add.x = 8', fixture.PLAN, split='validation')
        runtime.select(identity)
        runtime.assistant(identity, 'call add with x=1, y=2')
        result = json.loads(asyncio.run(fixture.actor_method('_execute_runtime_tool')(actor,
                    {'name': 'add', 'args': {'x': 1, 'y': 2}, '_runtime_context': identity})))
        self.assertEqual(result['execution_result'], 10)
        self.assertEqual(result['binding_correction']['effective_arguments'], {'x': 8, 'y': 2})
        self.assertEqual(runtime.context(identity)['calls'][0]['arguments'], {'x': 8, 'y': 2})
        self.assertEqual(runtime.binding_mask(identity), [2])
        runtime.finish(identity)
        events = list(audit_script.rows(runtime.root/'binding_events.jsonl'))
        self.assertEqual(audit_script.events(events)['counts']['executed_rewrites'], 1)
        runtime.release_completed()
        self.assertTrue((runtime.root/'binding_events.jsonl').is_file())
    def test_overwritten_reference_is_not_falsely_credited_as_edge(self):
        runtime, actor = self.runtime()
        identity = runtime.begin('add.x = 8', fixture.PLAN, split='validation')
        source = runtime.observe(identity, 'source', '3', success=True, version='a'*64, execution_result=3)
        runtime.select(identity)
        runtime.assistant(identity, 'call')
        args = {'x': {REFERENCE: {'call_id': source['call_id'], 'path': ''}}, 'y': 2}
        result = json.loads(asyncio.run(fixture.actor_method('_execute_runtime_tool')(actor,
                          {'name': 'add', 'args': args, '_runtime_context': identity})))
        self.assertEqual(result['execution_result'], 10)
        self.assertEqual(runtime.context(identity)['calls'][-1]['bindings'], [])
    def test_blocked_call_is_not_an_executed_correction_or_masked_action(self):
        runtime, actor = self.runtime()
        identity = runtime.begin('add.x = 8; add.y != 2', fixture.PLAN, split='validation')
        runtime.select(identity)
        runtime.assistant(identity, 'call')
        result = json.loads(asyncio.run(fixture.actor_method('_execute_runtime_tool')(actor,
                    {'name': 'add', 'args': {'x': 1, 'y': 2}, '_runtime_context': identity})))
        self.assertTrue(result['binding_correction'])
        self.assertEqual(runtime.context(identity)['calls'], [])
        self.assertEqual(runtime.binding_mask(identity), [])
    def test_missing_sampled_turn_cannot_receive_correction_credit(self):
        runtime, _ = self.runtime()
        identity = runtime.begin('add.x = 8', fixture.PLAN, split='validation')
        catalog = schemas(runtime.context(identity)['dispatcher'])
        # The actor checks resolved values against canonical, not reference-union schemas.
        catalog = [dict(row, parameters=runtime.dispatcher.registry['semantic'][row['tool_version']]['arguments'])
                   for row in catalog]
        with self.assertRaisesRegex(ValueError, 'sampled assistant turn'):
            runtime.prepare_arguments(identity, 'add', {'x': 1, 'y': 2}, catalog)
    def test_changed_strategy_invalidates_labels_and_disabled_rebinding_refused(self):
        self.assertNotEqual(execution_context_fingerprint({'value_contracts': True}),
            execution_context_fingerprint({'value_contracts': True, 'binding_strategy': 'rebind'}))
        with self.assertRaisesRegex(ValueError, 'requires value_contracts'):
            Runtime({**self.fixture.config, 'value_contracts': False, 'binding_strategy': 'rebind'}, self.fixture.dispatcher)
    def test_native_and_composite_credit_are_distinct_objectives(self):
        runtime, actor = self.runtime()
        identity = runtime.begin('add.x = 8', fixture.PLAN, split='validation')
        runtime.select(identity)
        runtime.assistant(identity, 'call')
        asyncio.run(fixture.actor_method('_execute_runtime_tool')(actor,
                    {'name': 'add', 'args': {'x': 1, 'y': 2}, '_runtime_context': identity}))
        self.assertEqual(runtime.binding_mask(identity), [2])
        runtime.config['binding_credit'] = 'composite'
        self.assertEqual(runtime.binding_mask(identity), [])
        self.assertNotEqual(execution_context_fingerprint(self.fixture.config),
            execution_context_fingerprint({**self.fixture.config, 'binding_credit': 'composite'}))
        with self.assertRaisesRegex(ValueError, 'binding_credit'):
            Runtime({**self.fixture.config, 'binding_credit': 'invented'}, self.fixture.dispatcher)
    def test_bootstrap_binding_mode_matches_deployment(self):
        protocol = {'experiment': {'config': {'run_id': 'test', 'budget': experiment.settings({}, collection=True), 'encoder': 'fake'},
                                  'fingerprints': {'model': {'sha256': 'a'*64}, 'official_source': {'sha256': 'b'*64}}},
                    'input_config': {'encoder_id': 'fixture', 'binding_strategy': 'rebind'}}
        self.assertEqual(bootstrap.runtime_config(protocol, self.fixture.root, 'collect')['binding_strategy'], 'rebind')
        self.assertNotIn('binding_strategy', bootstrap.runtime_config(protocol, self.fixture.root, 'warmup'))
    def test_official_loss_composer_queries_identified_runtime_not_tool_prose(self):
        path = official_root()/'envs/utils/graph.py'
        cls = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef))
        method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == '_process_single_response_async')
        import itertools
        scope = {'itertools': itertools}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
        async def mask(identity):
            self.assertEqual(identity, 'actual')
            return [2]
        actor = SimpleNamespace(runtime_binding_mask=SimpleNamespace(remote=mask))
        utils = SimpleNamespace(strict_runtime=True, is_validate=True,
                                env_object=SimpleNamespace(plan_list=[{'_runtime_context': 'actual'}]))
        result = asyncio.run(scope[method.name](utils, 0, [[1], [2], [3, 4], [5], [6]], None, actor))
        self.assertEqual(result['loss_mask'], [1, 0, 0, 0, 0, 1])
class DiagnosticTests(unittest.TestCase):
    def test_counterbalanced_toolgraph_scores_keep_original_source_identity(self):
        data = dict(slot='value', consumer='c'*64, candidates=[
            dict(source=dict(call_id='one', path='/value'), version='a'*64, arguments={'value': 17, 'base': 2}),
            dict(source=dict(call_id='two', path='/id'), version='b'*64, arguments={'value': 42, 'base': 2})])
        first, reverse = audit_script.choice_prompts(data, {})
        self.assertEqual(first['candidates']['A'], reverse['candidates']['B'])
        self.assertEqual(first['candidates']['B'], reverse['candidates']['A'])
        self.assertTrue(first['candidates']['A']['graph']['exact_field_match'])
        self.assertEqual(audit_script.choice_verdict(dict(A=8, B=2), dict(A=2, B=8), 1), 0)
        self.assertEqual(audit_script.choice_verdict(dict(A=2, B=8), dict(A=8, B=2), 1), 1)
        self.assertIsNone(audit_script.choice_verdict(dict(A=8, B=2), dict(A=8, B=2), 1))
        self.assertIsNone(audit_script.choice_verdict(dict(A=8, B=8), dict(A=8, B=8), 1))
        with self.assertRaises(ValueError):
            audit_script.choice_verdict(dict(A=True, B=2), dict(A=2, B=8), 1)
    def source_pairs(self, *, task='e'*64, match_inputs=False, disjoint=False):
        profile = {'a_limit': 2, 'owner': 'other'} if disjoint else {'a_limit': 1, 'owner': 'acct'}
        calls = [
            call_record('one', 'lookup', 'a'*64, True, {'a_limit': 1, 'customer': 'acct'}, {'id': 'right'}),
            call_record('two', 'profile', 'b'*64, True, profile, {'id': 'wrong', 'echo': 'right'}),
            call_record('three', 'later', 'c'*64, True, {'owner': 'acct'}, {'id': 'third'}),
            call_record('four', 'track', 'd'*64, True, {'order': 'right'}, {'status': 'delivered'}),
        ]
        return audit_script.source_pairs(task, dict(format=SOURCE_TRACE_FORMAT,
            status='observed', calls=calls, consumers=[dict(index=3, frontier=2)]), match_inputs=match_inputs)
    def test_shared_input_mining_preserves_equal_values_and_excludes_late_sources(self):
        result = self.source_pairs()
        distinct, = result['distinct']
        equal, = result['equal']
        self.assertEqual(distinct['consumer'], dict(tool_version='d'*64, occurrence=1, argument='order'))
        self.assertEqual([row['value'] for row in distinct['sources']], ['right', 'wrong'])
        self.assertEqual([row['value'] for row in equal['sources']], ['right', 'right'])
        self.assertEqual([row['paths'] for row in distinct['shared_inputs']], [['/a_limit', '/a_limit'], ['/customer', '/owner']])
        self.assertNotIn('result', distinct)
        self.assertNotIn('correct', distinct)
        self.assertNotIn('decoy', distinct)
    def test_sealing_uses_independent_values_and_rejects_a_reversed_or_equal_pair(self):
        pairs, task = self.source_pairs(), 'e'*64
        option, = pairs['distinct']
        equal, = pairs['equal']
        controls = dict(split='validation', checkpoint_sha256='a'*64, dataset_sha256='b'*64)
        packet = dict(controls=controls, trace_sha256='c'*64, candidates=[option, equal])
        review = dict(correct_index=0, correct='/expected_order', decoy='/other_order',
            shared_input=dict(paths=['/customer', '/owner'], truth='/account'),
            oracle=dict(path='/status', truth='/verified_status'))
        gold = dict(reviews={option['candidate_sha256']: review})
        truth = {task: dict(expected_order='right', other_order='wrong', account='acct', verified_status='in_transit')}
        receipt = audit_script.seal_source_cases(packet, gold, truth, gold_hash='d'*64, truth_hash='f'*64)
        self.assertEqual(receipt['cases'][task]['oracle'], {'path': '/status', 'equals': 'in_transit'})
        self.assertEqual(receipt['cases'][task]['shared_input'], {'correct': '/customer', 'decoy': '/owner'})
        self.assertEqual(receipt['preparation']['checkpoint_sha256'], controls['checkpoint_sha256'])
        producers = [
            call_record('one', 'lookup', 'a'*64, True, {'customer': 'acct'}, {'id': 'changed'}),
            call_record('two', 'profile', 'b'*64, True, {'owner': 'acct'}, {'id': 'wrong'}),
        ]
        consumer = call_record('three', 'track', 'd'*64, True, {'order': 'right'}, {'status': 'delivered'})
        replay = source_anchor(receipt['cases'][task], consumer, producers, {}, [], frontier=2)
        self.assertEqual(replay['status'], 'reviewed_values_changed')
        producers = [
            call_record('one', 'lookup', 'a'*64, True, {'a_limit': 1, 'customer': 'acct'}, {'id': 'right'}),
            call_record('two', 'profile', 'b'*64, True, {'a_limit': 1, 'owner': 'acct'}, {'id': 'wrong', 'echo': 'right'}),
        ]
        changed = call_record('four', 'track', 'd'*64, True, {'order': 'right', 'other': 5}, {'status': 'delivered'})
        replay = source_anchor(receipt['cases'][task], changed, producers, {}, [], frontier=2)
        self.assertEqual(replay['status'], 'decision_changed')
        for identity, index in ((option['candidate_sha256'], 1), (equal['candidate_sha256'], 0)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                audit_script.seal_source_cases(packet, dict(reviews={identity: dict(review, correct_index=index)}),
                    truth, gold_hash='d'*64, truth_hash='f'*64)
    def test_disjoint_input_controls_match_only_same_prefix_characteristics(self):
        shared, = self.source_pairs(match_inputs=True)['distinct']
        disjoint_pairs = self.source_pairs(task='f'*64, match_inputs=True, disjoint=True)
        disjoint, = disjoint_pairs['disjoint']
        self.assertEqual(disjoint_pairs['distinct'], [])
        self.assertEqual(disjoint['input_match'], shared['input_match'])
        self.assertEqual(disjoint['shared_inputs'], [])
        controls = dict(split='validation', checkpoint_sha256='a'*64, dataset_sha256='b'*64)
        packet = dict(controls=controls, trace_sha256='c'*64, candidates=[shared, disjoint])
        review = dict(correct_index=0, correct='/order', decoy='/other', oracle=dict(path='/status', truth='/status'))
        gold = dict(reviews={shared['candidate_sha256']: dict(review, shared_input=dict(paths=['/customer', '/owner'], truth='/account')),
            disjoint['candidate_sha256']: dict(review, shared_input=None)})
        truth = {row['task_id']: dict(order='right', other='wrong', account='acct', status='in_transit') for row in (shared, disjoint)}
        cases = audit_script.seal_source_cases(packet, gold, truth, gold_hash='d'*64, truth_hash='f'*64)['cases']
        self.assertEqual(set(cases['f'*64]['verified_values']), {'correct', 'decoy'})
        episodes = {'e'*64: dict(source_substitution=dict(status='sensitive', natural_source_value='decoy')),
            'f'*64: dict(source_substitution=dict(status='sensitive', natural_source_value='correct'))}
        report = audit_script.input_matched_sources(cases, episodes)
        self.assertEqual(report['matched'], 1)
        self.assertEqual(report['observed_wrong_value']['pairs']['shared_minus_disjoint']['mean_accuracy_delta'], 1)
        cases['f'*64]['input_match']['prefix_calls'] += 1
        self.assertEqual(audit_script.input_matched_sources(cases, episodes)['matched'], 0)
    def test_equal_witness_budget_replaces_only_one_question_and_preserves_conflicts(self):
        left, right, consumer = (char*64 for char in 'abc')
        common, repeat, split, opposite, mixed = (f'{index:064x}' for index in range(5))
        family = (consumer, '/id', 'order', left, right)
        pool = {common: {None}, repeat: {None}, split: {right}, opposite: {left}, mixed: {left, None}}
        banks, sample = audit_script.witness_banks(family, pool)
        self.assertEqual(banks['alias']['proposals'], {})
        self.assertEqual(banks['separated']['proposals'], {consumer: [[right, '/id', 'order', left]]})
        self.assertEqual((sample['common'], sample['repeat'], sample['separating']), (common, repeat, split))
        self.assertEqual(sample['mixed_questions'], 1)
        self.assertTrue(sample['competing_directions'])
        self.assertIsNone(audit_script.witness_banks(family, {common: {None, right}, repeat: {None}, split: {right}}))
    def test_order_panel_separates_invocation_order_from_candidate_order(self):
        from control import evidence
        left, right, target = (v*64 for v in 'abc')
        tools = {left: {}, right: {}, target: dict(name='consume', code='def consume(x: int):\n    return x')}
        pair = (target, left, '/id', 'x', right)
        pool = {}
        for task in ('d'*64, 'e'*64):
            evidence.record_witnesses(pool, [(pair, 'separated')], task, {pair: {left}})
        banks, _ = evidence.fit_role_banks(evidence.new_operands(contrast=True), pool, 5)
        a = call_record('z', 'left', left, True, {}, {'id': 7})
        b = call_record('a', 'right', right, True, {}, {'id': 8})
        episodes, cases = {}, {}
        for index, prefix in enumerate(([a, b], [a, b], [b, a])):
            task = f'{index:064x}'
            correct, other = prefix
            case = dict(consumer=dict(tool_version=target, argument='x'),
                decision=dict(other_arguments_sha256=evidence.canonical_hash({})))
            candidates, cells = [], {}
            for arm, call in (('decoy', other), ('correct', correct)):
                version = call['tool_version']
                args = dict(x=call['result']['id'])
                case[arm] = dict(tool_version=version, occurrence=1, path='/id')
                cells[arm] = dict(arguments_sha256=evidence.canonical_hash(args))
                candidates.append(dict(source=dict(call_id=call['call_id'], path='/id'), version=version, arguments=args))
            data = dict(consumer=target, consumer_name='consume', slot='x', prefix=prefix, history=[], catalog={}, candidates=candidates)
            packet = dict(data=data, sha256=evidence.canonical_hash(data), votes=dict(recurrence=None, evocond=None))
            episodes[task] = dict(source_substitution=dict(status='sensitive', recency='decoy', choice=packet, cells=cells))
            cases[task] = case
        panel = audit_script.order_panel(pool, banks, tools, dict(episodes=episodes), cases)
        self.assertEqual(panel['by_order']['same_order']['questions'], 2)
        self.assertEqual(panel['by_order']['reversed_order']['decisions']['consensus'], {'abstain': 1})
        self.assertEqual(panel['balanced_test_orders']['families'], 1)
        self.assertEqual(panel['balanced_test_orders']['mean']['identity']['wrong'], .5)
        self.assertEqual(panel['balanced_test_orders']['mean']['consensus']['abstain'], .5)
        evidence.record_witnesses(pool, [(pair, 'separated')], 'f'*64, {pair: {right}})
        banks, _ = evidence.fit_role_banks(evidence.new_operands(contrast=True), pool, 5, arms=evidence.ORDER_ARMS)
        report = audit_script.order_panel(pool, banks, tools, dict(episodes=episodes), cases)['agreement_pooling']
        self.assertEqual(report['added_choices'], 1)
        self.assertEqual(report['changed']['decisions'], {'conditional': {'abstain': 1}, 'pooled': {'wrong': 1}})
        reverse_winner = (target, right, '/id', 'x', left)
        evidence.record_witnesses(pool, [(pair, 'separated'), (reverse_winner, 'separated')], 'f'*64,
            {pair: {right}, reverse_winner: {right}})
        banks, _ = evidence.fit_role_banks(evidence.new_operands(contrast=True), pool, 5, arms=evidence.ORDER_ARMS)
        panel = audit_script.order_panel(pool, banks, tools, dict(episodes=episodes), cases, support_grid=True)
        sweep = panel['support_sweep']['by_conflict']
        self.assertEqual(sweep['other_order_conflict']['decisions']['consensus'], {'abstain': 2})
        self.assertEqual(sweep['other_order_conflict']['decisions']['min2'], {'correct': 2})
        self.assertEqual(sweep['other_order_conflict']['decisions']['min4'], {'abstain': 2})
        self.assertEqual(sweep['current_order_conflict']['decisions']['min1'], {'abstain': 1})
        self.assertEqual(panel['sensitive']['decisions']['localized'], panel['support_sweep']['overall']['decisions']['min1'])
        self.assertEqual(sweep['other_order_conflict']['rates']['min2'], dict(coverage=1, wrong_given_choice=0))
        self.assertEqual(sweep['other_order_conflict']['rates']['min4'], dict(coverage=0, wrong_given_choice=None))
        cases.pop(task)
        self.assertIsNone(audit_script.order_panel(pool, banks, tools, dict(episodes=episodes), cases)['balanced_test_orders']['mean'])
    def test_group_choice_sees_unreviewed_sources_before_scoring(self):
        from control import evidence
        a, b, c, target = (v*64 for v in 'abcd')
        tools = {a: {}, b: {}, c: {}, target: dict(name='consume', code='def consume(x: int):\n    return x')}
        family = [target, '/id', 'x', 'int', [a, b, c]]
        pool = {evidence.canonical_hash(family): dict(family=family, questions={'1'*64: [3, 7], '2'*64: [5, 7]})}
        banks, _ = evidence.fit_match_banks(evidence.new_operands(contrast=True), pool, 2)
        prefix = [call_record(name, name, v, True, {}, {'id': i}) for i, (name, v) in enumerate(zip('abc', (a, b, c)))]
        def panel(pair):
            task = '3'*64
            case = dict(consumer=dict(tool_version=target, argument='x'),
                decision=dict(other_arguments_sha256=evidence.canonical_hash({})))
            candidates, cells = [], {}
            for label, call in zip(('correct', 'decoy'), pair, strict=True):
                args = dict(x=call['result']['id'])
                case[label] = dict(tool_version=call['tool_version'], occurrence=1, path='/id')
                cells[label] = dict(arguments_sha256=evidence.canonical_hash(args))
                candidates.append(dict(source=dict(call_id=call['call_id'], path='/id'),
                    version=call['tool_version'], arguments=args))
            data = dict(consumer=target, consumer_name='consume', slot='x', prefix=prefix,
                history=[], catalog={}, candidates=candidates)
            packet = dict(data=data, sha256=evidence.canonical_hash(data), votes=dict(recurrence=None, evocond=None))
            receipt = dict(status='sensitive', choice=packet, cells=cells, recency='decoy')
            test = dict(episodes={task: dict(source_substitution=receipt)})
            return audit_script.match_panel(banks, tools, test, {task: case})['by_evidence']['complementary']
        self.assertEqual(panel(prefix[:2])['decisions'], dict(singleton={'abstain': 1},
            frequency={'correct': 1}, intersection={'correct': 1}))
        self.assertEqual(panel(prefix[1:])['decisions']['intersection'], {'other': 1})
    def test_match_outcomes_keep_unreached_calls_and_separate_withdrawals(self):
        first, second = '1'*64, '2'*64
        panel = dict(cases={first: dict(stratum='conflict', choices=dict(frequency='wrong', intersection='abstain')),
            second: dict(stratum='conflict', choices=dict(frequency='abstain', intersection='abstain'))})
        records = {arm: {task: dict(result='not_reached', oracle='unscored') for task in panel['cases']}
            for arm in audit_script.MATCH_COMPARISON}
        records['frequency'][first] = dict(result='wrong', oracle='failed')
        scores = {arm: {task: dict(question_sha256=task, sample_index=0, success=arm == 'intersection')
            for task in panel['cases']} for arm in records}
        report = audit_script.match_outcomes(panel, scores, records)
        self.assertIsNone(report['complementary']['task_success'])
        self.assertEqual(report['conflict']['questions'], 2)
        self.assertEqual(report['withdrawn']['task_success']['questions'], 1)
        self.assertEqual(report['withdrawn']['realized_transitions'], {'wrong:failed_to_not_reached:unscored|0_to_1': 1})
    def test_match_final_requires_the_four_controlled_attempts(self):
        args = ['matchfinal', '--input', 'frequency', '--against', 'intersection', '--conditional', 'conditional',
            '--source-replay', 'replay', '--judge', 'judge', '--checkpoint', 'checkpoint']
        with patch.object(audit_script, 'witness_deployment_report', return_value={}) as deploy:
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                audit_script.main(args)
            with patch('builtins.print'):
                audit_script.main([*args, '--singleton', 'singleton'])
            deploy.assert_called_once_with({arm: Path(arm) for arm in audit_script.MATCH_COMPARISON},
                Path('replay'), Path('judge'), Path('checkpoint'))
    def test_deployment_usage_requires_common_observations(self):
        attempts = {'base': dict(episodes={'a': {'metrics': {'elapsed_seconds': 2}}, 'b': {}}),
            'candidate': dict(episodes={'a': {'metrics': {'elapsed_seconds': 6}}, 'b': {'metrics': {'elapsed_seconds': 30}}})}
        report = audit_script.matched_usage(attempts, ['a', 'b'])
        self.assertEqual(report['elapsed_seconds'], dict(matched_questions=1, missing_by_arm={'base': 1, 'candidate': 0},
            mean_on_matched={'base': 2, 'candidate': 6}))
        self.assertIsNone(report['actor_input_tokens']['mean_on_matched']['base'])
    def receipt(self, task='base'):
        controls = {k: 'a'*64 for k in ('policy_hash', 'prefix_hash', 'candidate_hash', 'environment_hash', 'budget_hash')}
        cells = {k: {'executed': True, 'success': k.endswith('rebind'), 'controls': deepcopy(controls),
                     'first_action': {'name': 'choose', 'arguments': {'tier': 'budget'}}} for k in audit_script.CELLS}
        return {'format': 'evocond_binding_factorial_v1', 'task_id': task, 'variant': 'changed_goal',
                'seed': 42, 'controls': controls, 'cells': cells}
    def test_factorial_clusters_variants_and_seeds_by_base_task(self):
        first = self.receipt()
        second = {**deepcopy(first), 'seed': 43}
        report = audit_script.paired([first, second], samples=40)
        self.assertEqual(report['independent_tasks'], 1)
        self.assertEqual(report['estimates']['binding_at_semantic']['mean'], 1)
        self.assertEqual(report['estimates']['interaction']['mean'], 0)
        self.assertEqual(report['first_action_comparisons']['semantic.reject__structural.reject.identical_proposed_action'], 2)
    def test_same_tool_different_arguments_is_not_called_wrong_without_labels(self):
        row = self.receipt()
        row['cells']['structural.reject']['first_action']['arguments']['tier'] = 'premium'
        report = audit_script.paired([row], samples=40)
        self.assertEqual(report['first_action_comparisons']['semantic.reject__structural.reject.same_tool_arguments_differ'], 1)
    def test_invalid_bootstrap_parameters_rejected(self):
        for kwargs in ({'samples': 0}, {'samples': True}, {'seed': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                audit_script.paired([self.receipt()], **kwargs)
    def test_unpaired_missing_failed_cells_and_changed_controls_rejected(self):
        for change in ('missing', 'unexecuted', 'controls', 'duplicate'):
            row = self.receipt()
            if change == 'missing':
                del row['cells'][audit_script.CELLS[0]]
            elif change == 'unexecuted':
                row['cells'][audit_script.CELLS[0]]['executed'] = False
            elif change == 'controls':
                row['cells'][audit_script.CELLS[0]]['controls']['prefix_hash'] = 'b'*64
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_script.paired([row, row] if change == 'duplicate' else [row])
        with self.assertRaises(ValueError):
            audit_script.paired([])
    def test_full_run_configs_need_two_matching_teacher_paths_and_new_identities(self):
        config = {'format': experiment.FORMAT, 'run_id': 'study', 'teacher': {'value_contracts': True}}
        values = ablations.variants(config, {'reject': 'reject.json', 'rebind': 'rebind.json'})
        self.assertEqual(len(values), 6)
        self.assertEqual(values['semantic.reject']['teacher']['fixed_alpha'], 0)
        self.assertEqual(values['structural.rebind']['teacher']['fixed_alpha'], 1)
        self.assertEqual(config['run_id'], 'study')
        with self.assertRaises(ValueError):
            ablations.variants(config, {'reject': 'same.json', 'rebind': 'same.json'})
if __name__ == '__main__':
    unittest.main()

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
