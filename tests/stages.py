# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Native-runtime phase barriers, private banks and paired checkpoints.'
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from control import dynamic, evidence, mixing as fusion, identity, relations, stage
from control.runtime import Runtime, task_identity
from control.evidence import OPERAND_PROBE_FORMAT, OPERAND_PROBE_MODES, REFERENCE, new_operands, resolve_arguments
from control.evidence import SOURCE_PROBE_FORMAT, canonical_hash
from tests import runtimes as fixtures
Backend, PLAN, dispatcher_class = fixtures.Backend, fixtures.PLAN, fixtures.dispatcher_class
class Encoder:
    def encode(self, text):
        return [1.0, .8 if 'Add' in text or 'sum' in text else -.8, .2]
    encode_query = encode
class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = dict(format='evocond_searl_runtime_v1', arm='teacher', run_id='conditional', root=str(root),
            registry_path=str(root/'registry.json'), policy_hash='a'*64, value_contracts=False, encoder_id='frozen',
            encoder_path='assets/encoder', contextual=dict(rollouts=2, alignment_steps=2, teacher_steps=2, minimum_labels=2, frozen_batches=1))
        self.dispatcher = dispatcher_class()(self.config['registry_path'], Backend())
        for name in ('add', 'format', 'report', 'verify'):
            spec = fixtures.RuntimeTests.tool(None, name)
            if name != 'add':
                spec['description'] = name+' a number'
            self.dispatcher.create(spec, {'x': 1, 'y': 2}, task_id='seed')
        self.runtime = Runtime(self.config, self.dispatcher, encoder=Encoder())
    def episodes(self):
        return [self.runtime.begin('sum and format', PLAN, split='train') for _ in range(2)]
    def execute(self, episode, success=True):
        context = self.runtime.context(episode)
        versions = list(context['dispatcher'].registry['semantic'])
        self.runtime.select(episode)
        self.runtime.charge(episode, 'actor', dict(input_tokens=100, output_tokens=10))
        for version in versions[:2]:
            spec = context['dispatcher'].registry['semantic'][version]
            self.runtime.observe(episode, spec['name'], {'value': 2}, success=True, version=version)
        self.runtime.finish(episode, task_success=success)
    def test_shared_bank_is_frozen_until_group_barrier(self):
        episodes = self.episodes()
        before = dynamic.digest(self.dispatcher.registry)
        for episode in episodes:
            self.execute(episode)
        self.assertEqual(dynamic.digest(self.dispatcher.registry), before)
        self.runtime.release_completed()
        self.assertNotEqual(dynamic.digest(self.dispatcher.registry), before)
        self.assertEqual(self.runtime.engine.phase, 1)
    def test_incomplete_group_cannot_publish(self):
        episode = self.runtime.begin('sum and format', PLAN, split='train')
        self.execute(episode)
        with self.assertRaises(ValueError):
            self.runtime.release_completed()
    def test_operand_mode_publishes_only_at_the_barrier_and_preserves_tool_order(self):
        root = self.runtime.root/'operand'
        root.mkdir()
        config = dict(self.config, root=str(root), registry_path=str(root/'registry.json'),
            contextual=dict(self.config['contextual'], variant='dataflow', top_k=4))
        dispatcher = dispatcher_class()(config['registry_path'], Backend(), initial_registry=self.dispatcher.registry)
        self.runtime = Runtime(config, dispatcher, encoder=Encoder())
        source, target = (dispatcher.registry['aliases'][name] for name in ('add', 'format'))
        for episode in self.episodes():
            first = self.runtime.observe(episode, 'add', {'value': 7}, version=source, success=True)
            argv, links = resolve_arguments({'x': {REFERENCE: {'call_id': first['call_id'], 'path': '/value'}},
                'y': 1}, [first])
            self.runtime.observe(episode, 'format', 8, version=target, success=True, arguments=argv, bindings=links)
            self.runtime.finish(episode, task_success=True)
        self.assertEqual(dispatcher.registry['operands']['targets'], {})
        self.runtime.release_completed()
        self.assertEqual(dispatcher.registry['operands']['targets'], {target: [[source, '/value', 'x']]})
        self.assertFalse(dispatcher.registry['relations']['edges'])
        self.assertFalse(self.runtime.schedule()['measure_actor_drift'])
        before = dynamic.digest(dispatcher.registry)
        episode = self.runtime.begin('sum and format again', PLAN, split='validation')
        initial = self.runtime.select(episode)
        self.assertEqual(initial['operand_hints'], [])
        self.runtime.assistant(episode, 'Fetch the value')
        first = self.runtime.observe(episode, 'add', {'value': 91}, version=source, success=True)
        next_turn = self.runtime.select(episode)
        self.assertEqual(next_turn['payload_hash'], next_turn['semantic_payload_hash'])
        hint, = next_turn['operand_hints']
        self.assertEqual(hint['value'][REFERENCE]['call_id'], first['call_id'])
        self.runtime.assistant(episode, 'Use the value')
        argv, links = resolve_arguments({'x': hint['value'], 'y': 1}, [first])
        self.runtime.observe(episode, 'format', 92, version=target, success=True, arguments=argv, bindings=links)
        self.assertEqual(self.runtime.context(episode)['operand_counts'], dict(offered=1, references=1, matched_hints=1))
        self.runtime.finish(episode, task_success=True)
        self.runtime.release_completed()
        self.assertEqual(dynamic.digest(dispatcher.registry), before)

    def test_operand_probe_keeps_the_first_eligible_prefix_and_candidates(self):
        registry = deepcopy(self.dispatcher.registry)
        source, target = (registry['aliases'][name] for name in ('add', 'format'))
        registry['operands'] = new_operands()
        registry['operands']['targets'][target] = [[source, '/value', 'x']]
        config = dict(self.config, contextual=dict(self.config['contextual'], variant='dataflow', top_k=4))
        points, offers, snapshots = [], [], []
        for mode in OPERAND_PROBE_MODES:
            folder = self.runtime.root/mode
            dispatcher = dispatcher_class()(folder/'registry.json', Backend(), initial_registry=registry)
            control = dict(format=OPERAND_PROBE_FORMAT, mode=mode, split='validation',
                checkpoint_sha256='a'*64, dataset_sha256='b'*64, protocol_sha256='c'*64,
                source_sha256='d'*64, environment_sha256='e'*64)
            if mode == 'withheld':
                control['collect_source_traces'] = True
            runtime = Runtime(config, dispatcher, encoder=Encoder(), probe_root=folder, operand_probe=control)
            with self.assertRaises(ValueError):
                runtime.begin('sum and format', PLAN, split='train')
            episode = runtime.begin('sum and format', PLAN, split='validation')
            runtime.select(episode)
            runtime.assistant(episode, 'Fetch the value')
            call = runtime.observe(episode, 'add', {'value': 91}, version=source, success=True)
            self.assertEqual(call['call_id'], 'call_1')
            selection = runtime.select(episode)
            self.assertEqual(selection['payload_hash'], selection['semantic_payload_hash'])
            self.assertFalse(runtime.context(episode)['operand_opportunities'])
            runtime.observe(episode, 'add', {'value': 92}, version=source, success=True)
            runtime.assistant(episode, 'Use the value')
            points.append(runtime.context(episode)['operand_opportunities']['confirmed'])
            offers.append(runtime.context(episode)['operand_counts']['offered'])
            snapshots.append(runtime.engine.snapshot)
            target = dispatcher.registry['aliases']['format']
            runtime.observe(episode, 'format', 92, version=target, success=True,
                arguments={'x': 91, 'y': 1}, source_consumer=True)
            runtime.finish(episode)
            outcome = json.loads((folder/'outcomes.jsonl').read_text(encoding='utf-8'))
            if mode == 'withheld':
                self.assertEqual(outcome['source_trace']['consumers'], [{'index': 2, 'frontier': 1}])
                self.assertEqual(outcome['source_trace']['calls'][0]['result'], {'value': 91})
            else:
                self.assertNotIn('source_trace', outcome)
            runtime.release_completed()
            self.assertEqual(runtime.engine.snapshot, snapshots[-1])
        self.assertEqual(offers, [0, 1, 1])
        self.assertEqual(points, [points[0]]*3)
        self.assertEqual(len(set(snapshots)), 1)
    def test_source_substitution_uses_one_consumer_and_prior_visible_values(self):
        class RecordingBackend(Backend):
            def __init__(self, invariant):
                self.replays = []
                self.invariant = invariant
            def run_function(self, source, name, inputs, timeout):
                self.replays.append((name, deepcopy(inputs)))
                if self.invariant:
                    return dict(run_success=True, result=10)
                return super().run_function(source, name, inputs, timeout)
        question = 'sum and format'
        task = task_identity(question)
        registry = deepcopy(self.dispatcher.registry)
        correct, decoy, consumer = (registry['aliases'][name] for name in ('add', 'report', 'format'))
        registry['operands'] = new_operands(contrast=True)
        registry['operands']['proposals'][consumer] = [[correct, '/value', 'x', decoy]]
        registry['operand_recurrence'] = new_operands()
        registry['operand_recurrence']['proposals'][consumer] = [[decoy, '/value', 'x']]
        case = dict(consumer=dict(tool_version=consumer, occurrence=1, argument='x'),
            correct=dict(tool_version=correct, occurrence=1, path='/value'),
            decoy=dict(tool_version=decoy, occurrence=1, path='/value'),
            shared_input=dict(correct='/x', decoy='/x'), oracle=dict(path='', equals=10))
        manifest = dict(format=SOURCE_PROBE_FORMAT, cases={task: case})
        protocol = dict(format=OPERAND_PROBE_FORMAT, mode='withheld', split='validation',
            checkpoint_sha256='a'*64, dataset_sha256='b'*64, protocol_sha256='c'*64,
            source_sha256='d'*64, environment_sha256='e'*64, source_cases_sha256=canonical_hash(manifest),
            source_choices=True)
        config = dict(self.config, contextual=dict(self.config['contextual'], variant='dataflow', top_k=4))
        for name, value, late, expected in (('distinct', 9, False, 'sensitive'),
                ('invariant', 9, False, 'invariant'), ('equal', 7, False, 'equal_values'),
                ('late', 9, True, 'source_not_observed')):
            with self.subTest(name=name):
                folder = self.runtime.root/name
                backend = RecordingBackend(name == 'invariant')
                dispatcher = dispatcher_class()(folder/'registry.json', backend, initial_registry=registry)
                runtime = Runtime(config, dispatcher, encoder=Encoder(), probe_root=folder,
                    operand_probe=protocol, source_manifest=manifest)
                episode = runtime.begin(question, PLAN, split='validation')
                runtime.select(episode)
                runtime.assistant(episode, 'Fetch the values')
                runtime.observe(episode, 'add', {'value': 7}, version=correct, success=True, arguments={'x': 1})
                args = dict(version=decoy, success=True, arguments={'x': 1, 'y': 8})
                if not late:
                    runtime.observe(episode, 'report', {'value': value}, **args)
                self.assertFalse(runtime.select(episode)['operand_hints'])
                runtime.assistant(episode, 'Format the value')
                if late:
                    runtime.observe(episode, 'report', {'value': value}, **args)
                runtime.observe(episode, 'format', 10, version=consumer, success=True,
                    arguments={'x': 7, 'y': 3}, source_consumer=True)
                context = runtime.context(episode)
                ledger = deepcopy(context['calls'])
                self.assertFalse(backend.replays)
                runtime.begin(question, PLAN, split='validation')
                actor = SimpleNamespace(method_runtime=runtime, runtime_finish=runtime.finish,
                    _runtime_sync_graph=lambda: None)
                fixtures.actor_method('runtime_complete_batch')(actor, [episode], [None], 'validation')
                self.assertEqual(context['calls'], ledger)
                receipt = json.loads((folder/'outcomes.jsonl').read_text(encoding='utf-8'))['source_substitution']
                self.assertEqual(receipt['status'], expected)
                if expected in ('sensitive', 'invariant'):
                    self.assertEqual(receipt['shared_input'], 'matched')
                    self.assertEqual(receipt['hint'], 'correct')
                    self.assertCountEqual(backend.replays, [('format', {'x': 7, 'y': 3}), ('format', {'x': 9, 'y': 3})])
                    packet = receipt['choice']
                    self.assertEqual(packet['sha256'], canonical_hash(packet['data']))
                    candidates = packet['data']['candidates']
                    self.assertEqual(candidates[packet['votes']['evocond']]['arguments'], {'x': 7, 'y': 3})
                    self.assertEqual(candidates[packet['votes']['recurrence']]['arguments'], {'x': 9, 'y': 3})
                    self.assertEqual([row['name'] for row in packet['data']['prefix']], ['add', 'report'])
                    self.assertNotIn('Format the value', [row['content'] for row in packet['data']['history']])
                    self.assertNotIn('oracle', packet['data'])
                else:
                    self.assertFalse(backend.replays)
                    self.assertNotIn('choice', receipt)
    def test_source_lookup_matches_prefix_and_uses_one_new_verified_result(self):
        question = 'sum and format the requested value'
        task = task_identity(question)
        registry = deepcopy(self.dispatcher.registry)
        first, rival, probe, consumer = (registry['aliases'][name] for name in ('add', 'report', 'verify', 'format'))
        registry['operands'] = new_operands(contrast=True)
        registry['operands']['targets'][consumer] = [[probe, '/value', 'x']]
        registry['operands']['proposals'][consumer] = [[first, '/value', 'x', rival]]
        case = dict(consumer=dict(tool_version=consumer, occurrence=1, argument='x'),
            correct=dict(tool_version=probe, path='/value', occurrence=1),
            decoy=dict(tool_version=rival, path='/value', occurrence=1),
            shared_input=dict(correct='/x', decoy='/x'), oracle=dict(path='', equals=13),
            verified_values=dict(correct=canonical_hash(12), decoy=canonical_hash(9), shared_input=canonical_hash(5)),
            decision=dict(prefix_sha256='a'*64, other_arguments_sha256=canonical_hash({'y': 1})))
        manifest = dict(format=SOURCE_PROBE_FORMAT, cases={task: case})
        config = dict(self.config, contextual=dict(self.config['contextual'], variant='dataflow', top_k=4))
        points = []
        for mode in ('control', 'reminder', 'route', 'guided'):
            folder = self.runtime.root/mode
            dispatcher = dispatcher_class()(folder/'registry.json', Backend(), initial_registry=registry)
            protocol = dict(format=OPERAND_PROBE_FORMAT, mode='deployed', split='validation',
                checkpoint_sha256='a'*64, dataset_sha256='b'*64, protocol_sha256='c'*64, source_sha256='d'*64,
                environment_sha256='e'*64, source_cases_sha256=canonical_hash(manifest), source_lookup=mode,
                source_lookup_budget=4)
            runtime = Runtime(config, dispatcher, encoder=Encoder(), probe_root=folder,
                operand_probe=protocol, source_manifest=manifest)
            episode = runtime.begin(question, PLAN, split='validation')
            inputs = dict(x=5, y=6)
            runtime.select(episode)
            runtime.assistant(episode, 'Gather both sources')
            runtime.observe(episode, 'add', dict(value=9), success=True, version=first, arguments=inputs)
            runtime.observe(episode, 'report', dict(value=9), success=True, version=rival, arguments=inputs)
            selection = runtime.select(episode)
            self.assertEqual(selection['lookup_offer']['plan']['tool'], 'verify')
            self.assertEqual('Two live sources are ambiguous' in selection['note'], mode != 'control')
            self.assertEqual('"tool":"verify"' in selection['note'], mode in ('route', 'guided'))
            if mode in ('route', 'guided'):
                runtime.assistant(episode, 'Call the evidence tool first')
                acquired = runtime.observe(episode, 'verify', dict(value=12), success=True, version=probe,
                    arguments=inputs, source_consumer=True)
                followup = runtime.select(episode)
                self.assertTrue(followup['lookup_followup'])
                self.assertFalse(followup['lookup_addition'])
                self.assertNotIn('lookup_offer', followup)
                hint, = followup['operand_hints']
                args, bindings = resolve_arguments(dict(x=hint['value'], y=1), [acquired])
            else:
                args, bindings = dict(x=9 if mode == 'control' else 8, y=1), []
            runtime.assistant(episode, 'Consume the operand')
            runtime.observe(episode, 'format', args['x']+args['y'], success=True, version=consumer, arguments=args,
                bindings=bindings, source_consumer=True)
            used = mode in ('route', 'guided')
            self.assertIs(runtime.check(episode, 'verify', inputs, [])['blocked'], used)
            runtime.finish(episode)
            receipt = json.loads((folder/'outcomes.jsonl').read_text(encoding='utf-8'))['source_lookup']
            self.assertEqual(receipt['result'], {'control': 'wrong', 'reminder': 'other', 'route': 'correct', 'guided': 'correct'}[mode])
            self.assertEqual(receipt['oracle'], 'passed' if used else 'failed')
            self.assertIs(receipt['target_aligned'], True)
            self.assertIs(receipt['called_first'], used)
            self.assertIs(receipt['used'], used)
            self.assertIs(receipt['followup_added'], False)
            points.append(receipt['eligible'])
        self.assertTrue(all(point == points[0] for point in points))
    def test_witness_deployment_uses_one_trained_pool_and_preserves_tool_budget(self):
        question = 'sum and format the requested value'
        task = task_identity(question)
        registry = deepcopy(self.dispatcher.registry)
        first, rival, consumer = (registry['aliases'][name] for name in ('add', 'report', 'format'))
        pool = {}
        pair = (consumer, first, '/value', 'x', rival)
        for base, kind in (('a'*64, 'alias'), ('b'*64, 'alias'), ('c'*64, 'separated'), ('d'*64, 'separated')):
            evidence.record_witnesses(pool, [(pair, kind)], base, {pair: {first}})
        case = dict(consumer=dict(tool_version=consumer, occurrence=1, argument='x'),
            correct=dict(tool_version=first, path='/value', occurrence=1),
            decoy=dict(tool_version=rival, path='/value', occurrence=1),
            shared_input=dict(correct='/x', decoy='/x'), oracle=dict(path='', equals=8),
            verified_values=dict(correct=canonical_hash(7), decoy=canonical_hash(9), shared_input=canonical_hash(5)),
            decision=dict(prefix_sha256='d'*64, other_arguments_sha256=canonical_hash({'y': 1})))
        manifest = dict(format=SOURCE_PROBE_FORMAT, cases={task: case})
        config = dict(self.config, contextual=dict(self.config['contextual'], variant='witnesses', top_k=4, horizon_steps=4))
        for arm in evidence.WITNESS_POLICIES:
            folder = self.runtime.root/arm
            dispatcher = dispatcher_class()(folder/'registry.json', Backend(), initial_registry=registry)
            protocol = dict(format=OPERAND_PROBE_FORMAT, mode='deployed', split='test', witness_arm=arm,
                witness_tool_budget=3, witness_pool_sha256=canonical_hash(pool), source_cases_sha256=canonical_hash(manifest),
                checkpoint_sha256='a'*64, dataset_sha256='b'*64, protocol_sha256='c'*64, source_sha256='d'*64,
                environment_sha256='e'*64)
            runtime = Runtime(config, dispatcher, encoder=Encoder(), probe_root=folder,
                operand_probe=protocol, source_manifest=manifest)
            runtime.engine.witness_pool = deepcopy(pool)
            banks, _ = evidence.fit_witness_banks(runtime.engine.registry['operands'], pool, runtime.engine.options['limit'])
            roles, _ = evidence.fit_role_banks(runtime.engine.registry['operands'], pool, runtime.engine.options['limit'],
                arms=evidence.ORDER_ARMS)
            banks.update(roles)
            if arm in evidence.MATCH_ARMS:
                family = [consumer, '/value', 'x', 'int', [first, rival]]
                runtime.engine.match_pool = {canonical_hash(family): dict(family=family,
                    questions={'c'*64: [1, 1], 'd'*64: [1, 1]})}
                grouped, _ = evidence.fit_match_banks(runtime.engine.registry['operands'],
                    runtime.engine.match_pool, runtime.engine.options['limit'])
                banks.update(grouped)
            else:
                runtime.engine.match_pool = None
            runtime.engine.witness_bank_hashes = {name: canonical_hash(bank) for name, bank in banks.items()}
            runtime.engine.freeze()
            runtime.engine.restore(runtime.engine.state())
            episode = runtime.begin(question, PLAN, split='test')
            inputs = dict(x=5, y=6)
            runtime.select(episode)
            runtime.assistant(episode, 'Read the result')
            runtime.observe(episode, 'add', dict(value=7), success=True, version=first, arguments=inputs)
            runtime.observe(episode, 'report', dict(value=9), success=True, version=rival, arguments=inputs)
            hints = runtime.select(episode)['operand_hints']
            self.assertEqual(bool(hints), arm != 'alias')
            runtime.assistant(episode, 'Use the tool input')
            runtime.observe(episode, 'format', 8, success=True, version=consumer, arguments=dict(x=7, y=1), source_consumer=True)
            self.assertTrue(runtime.check(episode, 'format', {}, [])['blocked'])
            runtime.finish(episode)
            receipt = json.loads((folder/'outcomes.jsonl').read_text(encoding='utf-8'))['witness_deployment']
            self.assertEqual((receipt['calls'], receipt['result'], receipt['oracle']), (3, 'correct', 'passed'))
    def test_match_pool_survives_restart_and_never_learns_from_failed_rollouts(self):
        root = self.runtime.root/'matches'
        root.mkdir()
        config = dict(self.config, root=str(root), registry_path=str(root/'registry.json'),
            contextual=dict(self.config['contextual'], variant='witnesses', top_k=4))
        dispatcher = dispatcher_class()(config['registry_path'], Backend(), initial_registry=self.dispatcher.registry)
        runtime = Runtime(config, dispatcher, encoder=Encoder())
        versions = dispatcher.registry['aliases']
        for stage_id, values in enumerate(((7, 7, 9), (11, 13, 11))):
            for success in (True, False):
                episode = runtime.begin(f'Find the value for example {stage_id}', PLAN, split='train')
                runtime.select(episode)
                runtime.assistant(episode, 'Collect three values')
                for name, value in zip(('add', 'report', 'verify'), values, strict=True):
                    runtime.observe(episode, name, dict(value=value), success=True, version=versions[name],
                        arguments=dict(x=2, y=3))
                runtime.select(episode)
                runtime.assistant(episode, 'Format the value')
                argument = values[0] if success else max(values)
                runtime.observe(episode, 'format', argument+1, success=True, version=versions['format'],
                    arguments=dict(x=argument, y=1), source_consumer=True)
                runtime.finish(episode, task_success=success)
            runtime.release_completed()
            state = json.loads(json.dumps(runtime.snapshot()))
            row, = state['contextual']['match_pool'].values()
            self.assertEqual(len(row['questions']), stage_id+1)
            self.assertEqual(set(state['contextual']['witness_bank_hashes']), set(evidence.WITNESS_POLICIES))
            dispatcher = dispatcher_class()(config['registry_path'], Backend())
            runtime = Runtime(config, dispatcher, encoder=Encoder())
            runtime.restore(state)
        banks, support = evidence.fit_match_banks(dispatcher.registry['operands'], runtime.engine.match_pool, 64)
        self.assertEqual(support['by_evidence']['complementary'], 1)
        self.assertEqual(canonical_hash(banks['intersection']), runtime.engine.witness_bank_hashes['intersection'])
        corrupt = runtime.engine.state()
        corrupt['match_pool'].clear()
        with self.assertRaises(ValueError):
            runtime.engine.restore(corrupt)
    def test_literal_candidates_cross_windows_and_restart_without_becoming_confirmed(self):
        for variant, batches in (('recurrence', 2), ('recurrence', 1), ('explicit', 1)):
            with self.subTest(variant=variant, batches=batches):
                root = self.runtime.root/f'{variant}{batches}'
                root.mkdir()
                config = dict(self.config, root=str(root), registry_path=str(root/'registry.json'),
                    contextual=dict(self.config['contextual'], variant=variant, frozen_batches=batches))
                dispatcher = dispatcher_class()(config['registry_path'], Backend(), initial_registry=self.dispatcher.registry)
                runtime = Runtime(config, dispatcher, encoder=Encoder())
                source, target = (dispatcher.registry['aliases'][name] for name in ('add', 'format'))
                for phase, value in enumerate((17, 42)):
                    question = f'Compute and format a value for question {phase}'
                    for _ in range(2):
                        episode = runtime.begin(question, PLAN, split='train')
                        runtime.observe(episode, 'add', {'value': value}, version=source, success=True)
                        runtime.observe(episode, 'format', value+1, version=target, success=True,
                            arguments={'x': value, 'y': 1})
                        runtime.finish(episode, task_success=True)
                    runtime.release_completed()
                    if phase == 0:
                        self.assertEqual(dispatcher.registry['operands']['targets'], {})
                        self.assertEqual(dispatcher.registry['operands']['proposals'], {})
                        if batches == 1:
                            snapshot = json.loads(json.dumps(runtime.snapshot()))
                            self.assertEqual(bool(snapshot['registry']['operands']['pending']), variant == 'recurrence')
                            dispatcher = dispatcher_class()(config['registry_path'], Backend())
                            runtime = Runtime(config, dispatcher, encoder=Encoder())
                            runtime.restore(snapshot)
                expected = {target: [[source, '/value', 'x']]} if variant == 'recurrence' else {}
                self.assertEqual(dispatcher.registry['operands']['targets'], {})
                self.assertEqual(dispatcher.registry['operands']['proposals'], expected)
                report = json.loads((root/'phases/phase1.json').read_text(encoding='utf-8'))
                self.assertEqual(report['operand_memory']['references'], 0)
                self.assertEqual(report['operand_memory']['new_literal_proposals'], int(variant == 'recurrence'))
                self.assertEqual(report['operand_memory']['new_confirmed_links'], 0)
                self.assertEqual(runtime.engine.operand_window, (set(), {}))

    def test_proposal_exposure_cannot_write_its_own_confirmation(self):
        root = self.runtime.root/'exposure'
        root.mkdir()
        config = dict(self.config, root=str(root), registry_path=str(root/'registry.json'),
            contextual=dict(self.config['contextual'], variant='dataflow', top_k=4))
        registry = deepcopy(self.dispatcher.registry)
        source, target = (registry['aliases'][name] for name in ('add', 'format'))
        registry['operands'] = new_operands()
        registry['operands']['proposals'][target] = [[source, '/value', 'x']]
        dispatcher = dispatcher_class()(config['registry_path'], Backend(), initial_registry=registry)
        runtime = Runtime(config, dispatcher, encoder=Encoder())
        questions = {}
        for index in range(32):
            question = f'Find and format the value for query {index}'
            draw = dynamic.digest(['operand_proposals', 42, task_identity(question)])
            questions.setdefault(draw[0] in '01234567', question)
        def group(runtime, visible):
            for ordinal in range(2):
                episode = runtime.begin(questions[visible], PLAN, split='train')
                context = runtime.context(episode)
                self.assertEqual(context['operand_policy'], dict(show_proposals=visible, proposals_in_bank=True,
                    allow_write=not visible))
                value = 17+ordinal
                result = runtime.observe(episode, 'add', {'value': value, 'count': value+20}, version=source, success=True)
                hints = runtime.select(episode)['operand_hints']
                self.assertEqual([item['status'] for item in hints], ['proposed'] if visible else [])
                argument = {REFERENCE: {'call_id': result['call_id'], 'path': '/value'}}
                if visible and ordinal:
                    argument = value
                runtime.assistant(episode, 'Format the value')
                argv, bindings = resolve_arguments({'x': argument, 'y': value+20}, [result])
                runtime.observe(episode, 'format', 1, version=target, success=True, arguments=argv, bindings=bindings)
                runtime.finish(episode, task_success=True)
        group(runtime, True)
        runtime.release_completed()
        bank = dispatcher.registry['operands']
        self.assertEqual(bank['targets'], {})
        self.assertEqual(bank['pending'], {})
        self.assertEqual(bank['proposals'], {target: [[source, '/value', 'x']]})
        state = json.loads(json.dumps(runtime.snapshot()))
        runtime = Runtime(config, dispatcher, encoder=Encoder())
        runtime.restore(state)
        group(runtime, True)
        group(runtime, False)
        runtime.release_completed()
        bank = dispatcher.registry['operands']
        self.assertEqual(bank['targets'], {target: [[source, '/value', 'x']]})
        self.assertEqual(bank['proposals'], {})
        report = json.loads((root/'phases/phase1.json').read_text(encoding='utf-8'))
        self.assertEqual(report['operand_policy']['write_eligible_rollouts'], 2)
        self.assertEqual(report['operand_memory']['confirmed_proposals'], 1)
    def test_evaluation_never_mutates_training_bank(self):
        before = dynamic.digest(self.dispatcher.registry)
        episode = self.runtime.begin('unseen', PLAN, split='test')
        self.execute(episode)
        self.runtime.release_completed()
        self.assertEqual(dynamic.digest(self.dispatcher.registry), before)
        self.assertEqual(self.runtime.engine.phase, 0)
    def test_evaluation_feedback_and_tools_do_not_enter_any_training_artifact(self):
        before = self.runtime.engine.state()
        for split in ('validation', 'test'):
            episode = self.runtime.begin('unseen '+split, PLAN, split=split)
            context = self.runtime.context(episode)
            spec = fixtures.RuntimeTests.tool(None, 'heldout')
            context['dispatcher'].create(spec, {'x': 1, 'y': 2}, task_id='heldout-only')
            with self.assertRaisesRegex(ValueError, 'active training plan'):
                self.runtime.subtask_feedback(episode, 'ST1', 1, source='heldout-grader')
            self.execute(episode)
            self.runtime.release_completed()
            self.assertEqual(self.runtime.engine.state(), before)
            self.assertFalse(self.runtime.engine.logs)
            self.assertFalse(self.runtime.engine.groups)
            self.assertNotIn('heldout', self.dispatcher.registry['aliases'])

    def test_no_extra_rollouts_or_execution_truth_labels(self):
        episodes = self.episodes()
        for episode in episodes:
            self.execute(episode, success=False)
        self.runtime.release_completed()
        memory = self.dispatcher.registry['relations']
        sample = next(iter(memory['edges'].values()))['events'][0]['samples'][0]
        self.assertEqual(sample['feedback'], -1)
        self.assertEqual(sample['granularity'], 'terminal')
        report = json.loads((self.runtime.root/'phases/phase0.json').read_text())
        self.assertEqual(report['extra_rollouts'], 0)
        self.assertEqual(report['original_rollouts'], 2)
        self.assertEqual(report['memory_value']['net_utility_lift']['n'], report['base_observations'])
        self.assertEqual(report['memory_sizes']['read_snapshot']['relations'], 0)
        self.assertGreater(report['memory_sizes']['pending_publication']['relations'], 0)
        self.assertFalse(report['memory_value']['deployment_decision'])
    def test_checkpoint_restores_all_conditional_artifacts(self):
        for episode in self.episodes():
            self.execute(episode)
        self.runtime.release_completed()
        self.runtime.set_policy_step(1)
        checkpoint = self.runtime.snapshot()
        self.runtime.engine.phase = 100
        self.runtime.restore(checkpoint)
        self.assertEqual(self.runtime.snapshot(), checkpoint)
    def test_actor_cannot_change_in_flight(self):
        self.episodes()
        with self.assertRaises(ValueError):
            self.runtime.set_policy_step(1)

    def test_rejected_extra_rollout_does_not_leave_a_live_context(self):
        episodes = self.episodes()
        groups = deepcopy(self.runtime.engine.groups)
        with self.assertRaisesRegex(ValueError, 'more than G'):
            self.runtime.begin('sum and format', PLAN, split='train', episode_id='extra')
        self.assertEqual(set(self.runtime.contexts), set(episodes))
        self.assertEqual(self.runtime.engine.groups, groups)
        for episode in episodes:
            self.execute(episode)
        self.runtime.release_completed()
        self.assertEqual(self.runtime.engine.phase, 1)

    def test_snapshot_options_cannot_mutate_live_nested_configuration(self):
        before = self.runtime.snapshot()
        captured = self.runtime.snapshot()
        captured['contextual']['options']['maximum_windows'] = 1
        captured['contextual']['options']['metric']['rank'] = 1
        self.assertEqual(self.runtime.snapshot(), before)

    def test_actor_alignment_io_failure_preserves_identity_and_requires_restore(self):
        engine = self.runtime.engine
        engine.teacher = dict(format=stage.bandit.TEACHER, dimension=1, weights=[[0.0]]*3, mean=[0.0], scale=[1.0])
        engine.teacher_bottom = engine.bottom
        engine.freeze()
        before = engine.state()
        policy = (self.runtime.policy_step, self.runtime.policy_hash)
        original_open = Path.open
        def interrupted(path, *args, **kwargs):
            if path.name == 'actorupdates.jsonl':
                raise OSError('Interrupted actor alignment')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', interrupted), self.assertRaisesRegex(OSError, 'actor alignment'):
            self.runtime.set_policy_step(1)
        self.assertEqual(engine.state(), before)
        self.assertEqual((self.runtime.policy_step, self.runtime.policy_hash), policy)
        for action in (self.runtime.snapshot, lambda: self.runtime.set_policy_step(1)):
            with self.assertRaisesRegex(ValueError, 'fresh runtime'):
                action()

    def test_rejected_actor_alignment_does_not_commit_policy_step(self):
        policy = (self.runtime.policy_step, self.runtime.policy_hash)
        with patch.object(self.runtime.engine, 'actor_changed', side_effect=ValueError('invalid alignment')):
            with self.assertRaisesRegex(ValueError, 'invalid alignment'):
                self.runtime.set_policy_step(1)
        self.assertEqual((self.runtime.policy_step, self.runtime.policy_hash), policy)

    def test_returned_alignment_receipt_cannot_modify_saved_actor_history(self):
        report = self.runtime.set_policy_step(1)
        before = deepcopy(self.runtime.engine.actor_updates)
        report['actor'] = 'changed'
        report['drift']['reason'] = 'changed'
        self.assertEqual(self.runtime.engine.actor_updates, before)

    def test_unrepresentable_confidence_allocation_fails_before_collection(self):
        for options in ({'beta': 5e-324}, {'maximum_windows': 10**400}, {'epsilon': 5e-324}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                stage.settings(options)

    def test_publication_conflict_requires_a_fresh_paired_runtime(self):
        episodes = self.episodes()
        for episode in episodes:
            self.execute(episode)
        phase = self.runtime.engine.phase
        with patch.object(self.runtime.engine, 'publish', side_effect=RuntimeError('Registry changed')):
            with self.assertRaisesRegex(RuntimeError, 'Registry changed'):
                self.runtime.release_completed()
        self.assertEqual(self.runtime.engine.phase, phase)
        with self.assertRaisesRegex(ValueError, 'fresh runtime'):
            self.runtime.begin('next', PLAN, split='train')
    def test_contextual_path_has_no_rebinding_or_recovery_schema(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        result = self.runtime.select(episode)
        self.assertTrue(result['contextual'])
        self.assertNotIn('recovery', self.runtime.context(episode))
        self.assertEqual(result['alpha'], 0)
        self.assertNotIn('alpha', result['note'])
    def test_cached_payload_does_not_intervene_twice(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        first = self.runtime.select(episode)
        second = self.runtime.select(episode)
        self.assertEqual(first, second)
        self.assertEqual(len(self.runtime.context(episode)['cost_receipts']), 1)
    def test_evaluation_records_actual_outcome_without_training_publication(self):
        episode = self.runtime.begin('unseen', PLAN, split='test')
        self.execute(episode, success=False)
        self.runtime.finish(episode, task_success=False)
        rows = [json.loads(line) for line in (self.runtime.root/'outcomes.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]['success'])
        self.assertEqual(rows[0]['metrics']['semantic_fallbacks'], 1)
        self.assertEqual(rows[0]['metrics']['fallback_payload_matches'], 1)
        self.assertEqual(rows[0]['metrics']['payload_changes'], 0)
        self.assertEqual(rows[0]['metrics']['candidate_set_changes'], 0)
        self.assertGreater(rows[0]['metrics']['selected_payload_bytes'], 0)
        self.assertEqual(rows[0]['runtime_sha256'], dynamic.digest(self.runtime.config))
        retrieval = json.loads((self.runtime.root/'retrievals.jsonl').read_text())
        self.assertEqual(retrieval['exposure']['selected']['versions'],
            [schema['tool_version'] for schema in self.runtime.context(episode)['selection_cache'][0]['schemas']])
        self.assertEqual(retrieval['exposure']['selected']['sha256'], retrieval['payload_hash'])
    def test_blind_zone_forces_semantic_payload_and_logs_only_once(self):
        episode = self.runtime.begin('unseen', PLAN, split='test')
        first = self.runtime.select(episode)
        self.assertTrue(first['abstention']['active'])
        self.assertEqual(first['alpha'], 0)
        self.assertFalse(first['edge_support'])
        path = self.runtime.root/'abstentions.jsonl'
        before = path.read_bytes()
        self.runtime.select(episode)
        self.assertEqual(path.read_bytes(), before)
        row = json.loads(before)
        self.assertEqual(row['reason'], 'no_eligible_history')
        self.assertNotIn('success', row)
    def test_signed_residual_norm_and_semantic_candidate_boundary(self):
        registry = deepcopy(self.dispatcher.registry)
        store = identity.catalogue(registry)
        source, target = list(registry['semantic'])[:2]
        episode = self.runtime.begin('new', PLAN, split='validation')
        view = self.runtime.engine.view(self.runtime.context(episode))
        from control.context import features
        event = dict(source=store['versions'][source], target=store['versions'][target], source_version=source,
            target_version=target, features=features(view, Encoder()), requirements=None, feedback=-1, granularity='terminal')
        registry['relations'] = relations.observe(registry['relations'], [event], base_id='old', actor='p')
        result = fusion.rank(registry, Encoder(), self.runtime.engine.alignment, view, completed=[source], recall=4)
        candidates = {row['version'] for row in result['candidates']}
        for ranking in result['rankings'].values():
            self.assertTrue({row['version'] for row in ranking} <= candidates)
        for row in result['candidates']:
            for direction in ('incoming', 'outgoing'):
                self.assertLessEqual(sum(value*value for value in row[direction]), 1)
    def test_absolute_boundary_zero_support_withdraws_structural_rank(self):
        registry = deepcopy(self.dispatcher.registry)
        store = identity.catalogue(registry)
        versions = list(registry['semantic'])[:2]
        source, target = (store['versions'][version] for version in versions)
        episode = self.runtime.begin('new', PLAN, split='validation')
        view = self.runtime.engine.view(self.runtime.context(episode))
        registry['relations']['outgoing'][source] = {target: 1}
        store['usage'][target] = ['a', 'b', 'c']
        cutoff = self.runtime.engine.metric['options']['absolute']
        receipt = dict(weight=0, mass=0, effective_count=0, support_by_base={}, minimum_distance=cutoff)
        with patch('control.relations.estimate', return_value=receipt):
            result = fusion.rank(registry, Encoder(), self.runtime.engine.alignment, view,
                completed=versions[:1], recall=4, metric=self.runtime.engine.metric)
        self.assertTrue(result['abstention']['semantic_fallback'])
        self.assertFalse(result['abstention']['active'])
        self.assertEqual(result['abstention']['reason'], 'zero_effective_support')
        self.assertFalse(result['edge_support'])
        self.assertEqual(result['rankings'][0], result['rankings'][1])
    def test_bad_protocol_and_unmetered_costs_are_rejected(self):
        with self.assertRaises(ValueError):
            stage.settings(dict(limit=200, horizon=100))
        episode = self.runtime.begin('new', PLAN, split='validation')
        with self.assertRaises(ValueError):
            self.runtime.charge(episode, 'actor', {'estimated_tokens': 5})

    def accounting(self, episode):
        context = self.runtime.context(episode)
        return deepcopy({key: context[key] for key in ('costs', 'cost_receipts', 'actor_metered', 'pending_relations',
            'terminal_success', 'completed') if key in context})

    def test_invalid_cost_receipts_do_not_change_metering_state(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        before = self.accounting(episode)
        for kind, quantities in (('tools', {'seconds': True}), ('retrieval', {'seconds': False}),
                                ('tools', {'seconds': 10**1000}), ('actor', None), ('tools', []),
                                ('actor', dict(input_tokens=True, output_tokens=0))):
            with self.subTest(kind=kind, quantities=quantities), self.assertRaises(ValueError):
                self.runtime.charge(episode, kind, quantities)
            self.assertEqual(self.accounting(episode), before)

    def test_actor_cost_overflow_does_not_mark_the_episode_as_metered(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        before = self.accounting(episode)
        for counts, price in ((1, 1e308), (10**1000, .001)):
            self.runtime.engine.options.update(actor_input_price=price, actor_output_price=price)
            with self.subTest(price=price), self.assertRaises(ValueError):
                self.runtime.charge(episode, 'actor', dict(input_tokens=counts, output_tokens=counts))
            self.assertEqual(self.accounting(episode), before)

    def test_cost_overflow_within_and_across_categories_preserves_prior_receipts(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        self.runtime.engine.options.update(tool_price=1., retrieval_price=1.)
        self.runtime.charge(episode, 'tools', dict(seconds=1e308))
        before = self.accounting(episode)
        for kind in ('tools', 'retrieval'):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.runtime.charge(episode, kind, dict(seconds=1e308))
            self.assertEqual(self.accounting(episode), before)

    def test_absorbing_label_requires_measured_actor_usage_and_can_retry_after_validation(self):
        episodes = self.episodes()
        episode = next(value for value in episodes if self.runtime.context(value)['ordinal'] ==
            self.runtime.context(value)['exploration_rollout'])
        before = self.accounting(episode)
        with self.assertRaisesRegex(ValueError, 'measured whole-episode'):
            self.runtime.finish(episode, task_success=False)
        self.assertEqual(self.accounting(episode), before)
        self.assertEqual(self.runtime.engine.logs, [])
        self.assertFalse((self.runtime.root/'outcomes.jsonl').exists())
        self.runtime.charge(episode, 'actor', dict(input_tokens=0, output_tokens=0))
        self.runtime.finish(episode, task_success=False)
        self.assertEqual(len(self.runtime.engine.logs), 1)
        self.runtime.finish(episode, task_success=False)
        self.assertEqual(len(self.runtime.engine.logs), 1)

    def test_late_teacher_label_validation_leaves_pending_relations_uncommitted(self):
        episodes = self.episodes()
        episode = next(value for value in episodes if self.runtime.context(value)['ordinal'] ==
            self.runtime.context(value)['exploration_rollout'])
        self.runtime.charge(episode, 'actor', dict(input_tokens=100, output_tokens=10))
        before = self.accounting(episode)
        with patch('control.bandit.validate', side_effect=ValueError('Invalid teacher label')):
            with self.assertRaisesRegex(ValueError, 'Invalid teacher label'):
                self.runtime.finish(episode, task_success=False)
        self.assertEqual(self.accounting(episode), before)
        self.assertEqual(self.runtime.engine.logs, [])
        self.runtime.finish(episode, task_success=False)
        self.assertEqual(len(self.runtime.engine.logs), 1)

    def test_completed_contextual_episode_cannot_accept_costs_or_new_visible_fields(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        self.execute(episode, success=False)
        before = self.accounting(episode)
        with self.assertRaisesRegex(ValueError, 'read-only'):
            self.runtime.visible_fields(episode, {'budget': 1})
        with self.assertRaises(ValueError):
            self.runtime.engine.charge(self.runtime.context(episode), 'tools', {'seconds': 1.})
        self.assertEqual(self.accounting(episode), before)

    def test_phase_io_failure_cannot_retry_or_advance_the_actor_in_place(self):
        for episode in self.episodes():
            self.execute(episode)
        registry = dynamic.digest(self.dispatcher.registry)
        phase = self.runtime.engine.phase
        with patch.object(self.runtime.engine, 'publish', side_effect=OSError('Phase publication failed')):
            with self.assertRaises(OSError):
                self.runtime.release_completed()
        for action in (self.runtime.release_completed, self.runtime.snapshot, lambda: self.runtime.set_policy_step(1)):
            with self.assertRaisesRegex(ValueError, 'fresh runtime'):
                action()
        self.assertEqual(self.runtime.engine.phase, phase)
        self.assertEqual(dynamic.digest(self.dispatcher.registry), registry)

    def test_visible_availability_comes_from_real_observed_results(self):
        episode = self.runtime.begin('new', PLAN, split='validation')
        context = self.runtime.context(episode)
        self.assertIsNone(self.runtime.engine.view(context)['available'])
        self.runtime.observe(episode, 'number', 3, success=True)
        available = self.runtime.engine.view(context)['available']
        self.assertTrue(available['number'])
        self.assertFalse(available['string'])
    def test_subtask_correctness_is_not_overridden_by_terminal_failure(self):
        episodes = self.episodes()
        for episode in episodes:
            context = self.runtime.context(episode)
            versions = list(context['dispatcher'].registry['semantic'])
            self.runtime.select(episode)
            self.runtime.charge(episode, 'actor', dict(input_tokens=100, output_tokens=10))
            for i, version in enumerate(versions[:2]):
                self.runtime.assistant(episode, '<subtask>ST'+str(i+1)+': step</subtask>')
                spec = context['dispatcher'].registry['semantic'][version]
                self.runtime.observe(episode, spec['name'], 3, success=True, version=version)
            self.runtime.subtask_feedback(episode, 'ST2', 1, source='unit_explicit_rule_scorer')
            self.runtime.finish(episode, task_success=False)
        self.runtime.release_completed()
        event = next(iter(self.dispatcher.registry['relations']['edges'].values()))['events'][0]['samples'][0]
        self.assertEqual(event['granularity'], 'subtask')
        self.assertEqual(event['feedback'], 1)
    def test_unknown_terminal_feedback_cannot_train_teacher(self):
        episode = self.runtime.begin('new', PLAN, split='train')
        with self.assertRaises(ValueError):
            self.runtime.finish(episode)
    def test_whole_ablation_is_fitted_and_checkpointed_only_at_training_barrier(self):
        config = deepcopy(self.config)
        config['contextual']['variant'] = 'whole'
        config['run_id'], config['root'] = 'whole', config['root']+'/whole'
        config['registry_path'] = config['root']+'/registry.json'
        dispatcher = dispatcher_class()(config['registry_path'], Backend())
        dispatcher.replace_registry(self.dispatcher.registry, expected_sha256=dynamic.digest(dispatcher.registry))
        self.runtime = Runtime(config, dispatcher, encoder=Encoder())
        original = deepcopy(self.runtime.engine.whole)
        for episode in self.episodes():
            self.execute(episode)
        self.assertEqual(self.runtime.engine.whole, original)
        self.runtime.release_completed()
        self.assertTrue(self.runtime.engine.whole['trained'])
        self.runtime.set_policy_step(1)
        snapshot = self.runtime.snapshot()
        self.runtime.restore(snapshot)
        self.assertEqual(self.runtime.snapshot(), snapshot)

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
