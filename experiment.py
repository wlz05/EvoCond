# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

'Freeze and launch isolated three-arm experiments using upstream online GIGPO.'
from __future__ import annotations
import argparse
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit
from xml.etree import ElementTree
from control.isolation import canonical_hash, validate_deployment
from control.runtime import validate_config as validate_runtime
from control.runtime import execution_context_fingerprint
from control.runtime import verify_checkpoint
from control.runtime import FORMAT as RUNTIME_FORMAT
from control.evidence import OPERAND_PROBE_FORMAT, OPERAND_PROBE_MODES, SOURCE_LOOKUP_MODES, WITNESS_POLICIES, operand_probe, source_cases
from splits import audit, file_digest, rows
from convert import prepared, validate_official_row, question_hash
from control.contracts import publish, relative, strict_json
from control import search
from namespace import install as install_packages
from source import reviewed
install_packages()
FORMAT = "evocond_searl_experiment_v1"
PIN = "b535d6199602bd9d747fc260bd29c77764799358"
ARMS = ("searl", "evocond", "teacher")
HERE = Path(__file__).resolve().parent
DEFAULTS = dict(gpus=8, batch_size=384, rollouts=8, epochs=1, max_prompt=4096,
                max_response=2048, max_context=32768, max_turns=6, save_freq=5, validation_freq=5,
                learning_rate=1e-6, seed=42, tail_policy='error', temperature=.7, top_p=.98, repetition_penalty=1.05)
def read(path):
    return strict_json(Path(path).read_text(encoding='utf-8-sig'), max_text=64*1024*1024)
def write_new(path, value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    publish(path, payload)
def directory_digest(path, *, model=False):
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Expected an artifact directory")
    if model:
        config = read(path / "config.json")
        if config.get("model_type") != "qwen3":
            raise ValueError("This protocol requires a Qwen3 backbone")
        files = sorted(p for p in path.iterdir() if p.is_file() and
                       (p.suffix == ".safetensors" or p.name in
                        ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                         "vocab.json", "merges.txt", "model.safetensors.index.json")))
        weights = [p for p in files if p.suffix == ".safetensors"]
        tokenizer = (path / "tokenizer.json").is_file() or all((path / n).is_file() for n in ("vocab.json", "merges.txt"))
        if not weights or not (path / "tokenizer_config.json").is_file() or not tokenizer:
            raise ValueError("Missing Qwen weights or tokenizer configuration")
        index = path / "model.safetensors.index.json"
        if index.exists():
            names = set(read(index).get("weight_map", {}).values())
            if not names or not names <= {p.name for p in weights}:
                raise ValueError("Incomplete model shard index")
    else:
        files = sorted(p for p in path.rglob("*") if p.is_file() and
                       (p.suffix in (".py", ".sh", ".yaml", ".yml", ".pydata", ".jinja2") or p.relative_to(path).as_posix() == 'configs/packages.json') and
                       not set(p.relative_to(path).parts) & {".git", "__pycache__", ".test-tmp", ".pytest_cache", ".venv", "venv", "runs", "outputs", "tests", "baselines", "archives", "assets"}
                       and not any(part.startswith(("tmp", ".evocond-backup-")) for part in p.relative_to(path).parts))
    if not files:
        raise ValueError("Empty artifact directory")
    inventory = {p.relative_to(path).as_posix(): file_digest(p) for p in files}
    return {"sha256": canonical_hash(inventory), "files": inventory}
def settings(value, *, collection=False):
    if not isinstance(value, dict):
        raise ValueError('Experiment budgets must be an object')
    unknown = set(value) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown budget fields: {sorted(unknown)}")
    result = {**DEFAULTS, **value}
    for key in set(DEFAULTS) - {"learning_rate", "tail_policy", "temperature", "top_p", "repetition_penalty"}:
        if type(result[key]) is not int or result[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid budget: {key}")
    if type(result["learning_rate"]) not in (float, int) or not 0 < result["learning_rate"] < 1:
        raise ValueError("Invalid learning rate")
    if result['tail_policy'] not in ('error', 'keep'):
        raise ValueError('Declare error or keep for the final training batch')
    for key, low, high in (('temperature', 0., 2.), ('top_p', 0., 1.), ('repetition_penalty', 0., 2.)):
        if type(result[key]) not in (int, float) or not low < result[key] <= high:
            raise ValueError('Invalid generation setting: '+key)
    if not collection and result["rollouts"] < 2:
        raise ValueError("Group-relative training requires at least two rollouts")
    if result["batch_size"] % result["gpus"]:
        raise ValueError("Training batch size must be divisible by GPU count")
    if result["max_context"] < result["max_prompt"] + result["max_response"]:
        raise ValueError("Context budget must fit initial prompt and one response")
    return result
def resolved(value, base=None):
    path = Path(value)
    if not path.is_absolute() and base is not None:
        path = Path(base)/path
    return str(path.resolve(strict=True))
def window_budget(budget, options, training_rows):
    from control.windows import layout
    count = options['frozen_batches']
    schedule = layout(training_rows, budget['batch_size'], count,
        tail=budget.get('tail_policy', 'error'), epochs=budget['epochs'])
    if budget['save_freq'] % count or budget['validation_freq'] % count:
        raise ValueError('Checkpoint and validation frequencies must land on frozen-window barriers')
    if options['horizon_steps'] != budget['max_turns']+1:
        raise ValueError('Uniform marking horizon must equal the actual native retrieval cap')
    return schedule

def training_schedule(config, training_rows):
    from control.windows import layout
    budget = config['budget']
    if config.get('design', {}).get('native'):
        count = config['design']['actor_batches']
        schedule = layout(training_rows, budget['batch_size'], count,
            tail=budget['tail_policy'], epochs=budget['epochs'])
        if any(budget[key] % count for key in ('save_freq', 'validation_freq')):
            raise ValueError('Native cadence controls save and validate only at actor barriers')
        return schedule
    from control.stage import settings as contextual_settings
    return window_budget(budget, contextual_settings(config['contextual']), training_rows)

def arms(config):
    if config.get('design') is None:
        return ARMS
    from study import validate
    return (validate(config['design'])['arm'],)
def validate_teacher_splits(teacher, alignment, identities):
    fitting, calibration = set(teacher["train_ids"]), set(teacher["calibration_ids"])
    if not (fitting | calibration) <= identities["train"]:
        raise ValueError("Teacher contains questions outside this experiment's training split")
    if fitting != set(alignment["train_ids"]) or calibration != set(alignment["calibration_ids"]):
        raise ValueError("Teacher and alignment fit/calibration identities differ")
    for split in ("validation", "test"):
        if set(teacher[split+"_ids"]) != identities[split] or set(alignment[split+"_ids"]) != identities[split]:
            raise ValueError(f"Teacher/alignment {split} identities differ from frozen dataset")
def teacher_options(teacher):
    allowed = {"teacher_path", "alignment_path", "encoder_id", "teacher_policy_mode", "value_contracts", "fixed_alpha", "binding_strategy", "trusted_alias_tools", "binding_credit", "guidance_mode", "tool_construction", "structure_policy", "reuse_boundary_mode"}
    if not isinstance(teacher, dict) or set(teacher) - allowed:
        raise ValueError("Unknown teacher configuration fields")
    if "value_contracts" in teacher and type(teacher["value_contracts"]) is not bool:
        raise ValueError("value_contracts must be a boolean")
    from control.binding import validate_strategy, validate_credit
    validate_strategy(teacher.get('binding_strategy', 'reject'), enabled=teacher.get('value_contracts', True))
    validate_credit(teacher.get('binding_credit', 'native_only'))
    from control.guidance import validate as validate_guidance
    validate_guidance(teacher.get('guidance_mode', 'legacy'))
    from control.primitive import validate_mode
    from control.budget import policy as structure_policy
    validate_mode(teacher.get('tool_construction', 'legacy'))
    structure_policy(teacher.get('structure_policy'))
    from control.boundary import validate_mode as boundary_mode
    boundary_mode(teacher.get('reuse_boundary_mode', 'off'))
    aliases = teacher.get('trusted_alias_tools', [])
    if not isinstance(aliases, list) or any(not isinstance(name, str) or not name for name in aliases):
        raise ValueError('trusted_alias_tools must be an explicit operator-approved list')
    alpha = teacher.get("fixed_alpha")
    if alpha is not None and (type(alpha) not in (float, int) or alpha not in (0., .25, .5, .75, 1.)):
        raise ValueError("fixed_alpha must be null (learned) or a declared five-action weight")
def rollout_contract(budget):
    return {key: budget[key] for key in ("max_turns", "max_context", "max_prompt", "max_response")}
def freeze(config, *, collection=False, base=None):
    if not isinstance(config, dict) or config.get("format") != FORMAT:
        raise ValueError("Unknown experiment configuration")
    result = json.loads(json.dumps(config))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", result.get("run_id", "")):
        raise ValueError("Invalid run_id")
    result["budget"] = settings(result.get("budget", {}), collection=collection)
    if result.get('design') is not None:
        from study import validate, setup
        result['design'] = validate(result['design'])
        setup(result)
        if result['design']['native'] and (result.get('contextual') is not None or result.get('teacher')):
            raise ValueError('Native SEARL keeps its tool graph and cannot use a contextual retrieval override')
    for key in ("official_root", "model", "encoder", "isolation_config", "isolation_receipt"):
        result[key] = resolved(result[key], base)
    root = Path(result["official_root"])
    version = reviewed(root, PIN)
    if version != PIN:
        raise ValueError("Official checkout must use the reviewed pinned commit")
    for filename in ("main_searl.sh", "verl/trainer/train.py", "envs/tools/creation.py"):
        if not (root / filename).is_file():
            raise ValueError(f"Incomplete official source: {filename}")
    parsed = urlsplit(result.get("search_url", ""))
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.path != "/retrieve"
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Explicit retrieval endpoint ending in /retrieve is required")
    validate_deployment(read(result["isolation_config"]), read(result["isolation_receipt"]))
    result["datasets"] = {s: resolved(result["datasets"][s], base) for s in ("train", "validation", "test")}
    paths = {s: Path(p) for s, p in result["datasets"].items()}
    if any(p.suffix != ".parquet" for p in paths.values()):
        raise ValueError("Upstream online trainer requires prepared Parquet datasets")
    split = audit(paths, "question")
    if not split["disjoint"]:
        raise ValueError("Train/validation/test questions or declared task/template groups overlap")
    identities = {}
    for name, path in paths.items():
        identities[name] = set()
        for row in rows(path):
            identity = question_hash(validate_official_row(row))
            if identity in identities[name]:
                raise ValueError(f"Duplicate independent question inside {name}")
            identities[name].add(identity)
    if (identities["train"] & (identities["validation"] | identities["test"]) or
            identities["validation"] & identities["test"]):
        raise ValueError("Normalized Unicode question identities overlap across splits")
    if split["datasets"]["train"]["rows"] < result["budget"]["batch_size"]:
        raise ValueError("Training dataset is smaller than one frozen batch")
    if result.get("dataset_provenance") not in ("author_preprocessed", "adapted_upstream"):
        raise ValueError("Declare author_preprocessed or adapted_upstream data provenance")
    preparation = prepared(paths, mode=result['dataset_provenance'],
        counts={name: value['rows'] for name, value in split['datasets'].items()})
    fingerprints = {"model": directory_digest(result["model"], model=True),
                    "official_source": directory_digest(root), "method_source": directory_digest(HERE),
                    "encoder": directory_digest_encoder(Path(result["encoder"])),
                    "isolation": file_digest(Path(result["isolation_config"])), 'dataset_preparation': preparation}
    position_limit = read(Path(result["model"]) / "config.json").get("max_position_embeddings")
    if result.get('design') is not None:
        from study import actor
        actor(read(Path(result['model'])/'config.json'))
    if type(position_limit) is not int or result["budget"]["max_context"] > position_limit:
        raise ValueError("Declared context exceeds the model's recorded position limit")
    if collection:
        if result.get("teacher") or result["budget"]["rollouts"] != 1:
            raise ValueError("Teacher bootstrap uses one rollout and no fitted teacher")
        return {"config": result, "split_audit": split, "fingerprints": fingerprints,
                "upstream_commit": PIN, "claim": "frozen-policy training-only teacher bootstrap; no Qwen optimizer update"}
    if result.get('design', {}).get('native'):
        count = result['design']['actor_batches']
        schedule = training_schedule(result, split['datasets']['train']['rows'])
        return dict(config=result, split_audit=split, fingerprints=fingerprints, upstream_commit=PIN,
            schedule=schedule, arm_methods={'searl': 'native_tool_graph' if count == 1 else 'native_tool_graph_actor_cadence'},
            claim='pinned SEARL tool-graph baseline on the declared eight-GPU execution environment')
    if result.get('contextual') is not None:
        from control.stage import settings as contextual_settings
        options = contextual_settings(result['contextual'])
        if options['rollouts'] != result['budget']['rollouts'] or result.get('teacher'):
            raise ValueError('Use the same native G rollouts and no legacy teacher artifacts')
        schedule = training_schedule(result, split['datasets']['train']['rows'])
        from control.windows import confidence
        result['contextual'] = confidence(options, schedule)
        methods = ({'teacher': result['design']['condition']} if result.get('design') is not None else
            dict(searl='semantic_control', evocond='conditional_identity_fixed_fusion', teacher=options['variant']))
        return {'config': result, 'split_audit': split, 'fingerprints': fingerprints, 'upstream_commit': PIN,
                'schedule': schedule, 'arm_methods': methods,
                'claim': 'matched contextual controls using native SEARL actor updates; not official SEARL reproduction; live validation required'}
    teacher = result.get("teacher", {})
    teacher_options(teacher)
    for key in ("teacher_path", "alignment_path"):
        teacher[key] = resolved(teacher[key], base)
    if teacher.get("teacher_policy_mode") not in ("frozen_controller_transfer", "semantic_fallback_on_policy_change"):
        raise ValueError("Online experiment requires explicit frozen transfer or semantic fallback; no implicit stale calibration")
    if not teacher.get("encoder_id"):
        raise ValueError("Teacher encoder provenance is required")
    # Artifacts are sealed before launch; no test-driven fallback or refitting.
    fingerprints["teacher"] = {key: file_digest(Path(teacher[key])) for key in ("teacher_path", "alignment_path")}
    from control.teacher import validate
    from control.ranking import validate_alignment
    fitted, alignment = read(teacher["teacher_path"]), read(teacher["alignment_path"])
    validate(fitted)
    from control.budget import policy as structure_policy
    validate_alignment(alignment, encoder_id=teacher["encoder_id"],
                       structure_policy=structure_policy(teacher.get("structure_policy")),
                       reuse_boundary_mode=teacher.get('reuse_boundary_mode', 'off'))
    validate_teacher_splits(fitted, alignment, identities)
    if fitted["policy_hash"] != fingerprints["model"]["sha256"] or fitted["alignment_hash"] != canonical_hash(alignment):
        raise ValueError("Teacher training provenance does not match initial policy/alignment")
    context = {**teacher, "value_contracts": teacher.get("value_contracts", True), "sample_tool_turns": True,
               "rollout_contract": rollout_contract(result["budget"]),
               "official_source_sha256": fingerprints["official_source"]["sha256"]}
    if fitted.get("execution_context_hash") != execution_context_fingerprint(context):
        raise ValueError("Teacher labels were collected under different execution controls or source versions")
    return {"config": result, "split_audit": split, "fingerprints": fingerprints,
            "upstream_commit": PIN, "claim": "modified online SEARL environment; not verified paper reproduction"}
def directory_digest_encoder(path):
    path = Path(path).resolve(strict=True)
    files = sorted(p for p in path.rglob("*") if p.is_file() and not set(p.relative_to(path).parts) & {".cache", ".git"})
    if not files or not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise ValueError("Encoder weights are missing")
    return canonical_hash({p.relative_to(path).as_posix(): file_digest(p) for p in files})
def runtimes(frozen, root):
    config, output = frozen["config"], {}
    for arm in arms(config):
        folder = root / arm / "runtime"
        value = dict(format="evocond_searl_runtime_v1", arm=arm, run_id=config["run_id"]+"_"+arm,
                     root=str(folder), registry_path=str(folder / "registry.json"),
                     policy_hash=frozen["fingerprints"]["model"]["sha256"], value_contracts=False,
                     sample_tool_turns=True, rollout_contract=rollout_contract(config["budget"]),
                     official_source_sha256=frozen["fingerprints"]["official_source"]["sha256"])
        if config.get('design') is not None:
            value.update(design=deepcopy(config['design']), epoch_batches=frozen['schedule']['batches_per_epoch'],
                actor_batches=config['design']['actor_batches'])
        if config.get('contextual') is not None:
            options = deepcopy(config['contextual'])
            options['variant'] = 'semantic' if arm == 'searl' else 'aligned' if arm == 'evocond' else options['variant']
            options['horizon_steps'] = config['budget']['max_turns']+1
            value.update(contextual=options, encoder_path=config['encoder'], encoder_id=frozen['fingerprints']['encoder'],
                         tool_construction='legacy', value_contracts=False, binding_credit='native_only')
            if frozen.get('schedule') is not None:
                value['epoch_batches'] = frozen['schedule']['batches_per_epoch']
        elif arm == "teacher":
            value.update(config["teacher"], encoder_path=config["encoder"])
            value["value_contracts"] = bool(config["teacher"].get("value_contracts", True))
        output[arm] = value
    return output
def checkpoint(root, arm, value, *, world_size=None, runtime=None):
    root = Path(root).resolve(strict=True)
    path = Path(value).resolve(strict=True)
    if path.parent != root / arm / "checkpoints" or not re.fullmatch(r"global_step_[1-9][0-9]*", path.name):
        raise ValueError("Resume checkpoint must belong to this arm and experiment")
    actor = path/'actor'
    if not actor.is_dir():
        raise ValueError('Incomplete paired checkpoint: missing actor directory')
    for item in ("actor/fsdp_config.json", "data.pt", "method_runtime/runtime.json",
                 "method_runtime/graphrag.json", "method_runtime/subtasks.graphml"):
        if not (path / item).is_file() or not (path / item).stat().st_size:
            raise ValueError(f"Incomplete paired checkpoint: missing or invalid {item}")
    metadata = read(actor/'fsdp_config.json')
    if (not isinstance(metadata, dict) or type(metadata.get('FSDP_version')) is not int
            or metadata['FSDP_version'] not in (1, 2) or type(metadata.get('world_size')) is not int
            or metadata['world_size'] < 1):
        raise ValueError('Invalid actor FSDP checkpoint metadata')
    if world_size is not None and (type(world_size) is not int or world_size != metadata['world_size']):
        raise ValueError('Actor checkpoint world size differs from the frozen GPU allocation')
    size = metadata['world_size']
    prefixes = ('model', 'optim', 'extra_state')
    shards = {item.name for item in actor.iterdir()
        if any(item.name.startswith(prefix+'_world_size_') for prefix in prefixes)}
    if len(shards) != 3*size:
        raise ValueError('Incomplete or mixed actor checkpoint shards')
    expected = {f'{prefix}_world_size_{size}_rank_{rank}.pt'
        for prefix in prefixes for rank in range(size)}
    if shards != expected or any(not (actor/name).is_file() or not (actor/name).stat().st_size for name in expected):
        raise ValueError('Incomplete or mixed actor checkpoint shards')
    state = read(path/'method_runtime/runtime.json')
    if (not isinstance(state, dict) or state.get('format') != RUNTIME_FORMAT or state.get('arm') != arm
            or type(state.get('policy_step')) is not int or state['policy_step'] != int(path.name[12:])
            or not isinstance(state.get('run_id'), str) or not state['run_id']
            or not isinstance(state.get('config_hash'), str) or not re.fullmatch('[a-f0-9]{64}', state['config_hash'])):
        raise ValueError('Runtime checkpoint identity or step differs from its actor checkpoint')
    if runtime is not None and (state['run_id'] != runtime['run_id'] or state['config_hash'] != canonical_hash(runtime)):
        raise ValueError('Runtime checkpoint differs from the frozen experiment configuration')
    # Nonempty sidecars can still contain interrupted JSON or GraphML writes.
    cache = read(path/'method_runtime/graphrag.json')
    if (not isinstance(cache, dict) or not isinstance(cache.get('execution_history'), dict)
            or not all(isinstance(value, dict) for value in cache['execution_history'].values())
            or not isinstance(cache.get('communities'), dict)
            or not all(isinstance(value, list) and all(isinstance(name, str) for name in value)
                for value in cache['communities'].values())
            or not isinstance(cache.get('community_summaries'), dict)
            or not all(isinstance(value, str) for value in cache['community_summaries'].values())
            or not isinstance(cache.get('global_summary'), str)):
        raise ValueError('Invalid paired GraphRAG cache')
    try:
        graphml = ElementTree.parse(path/'method_runtime/subtasks.graphml').getroot()
    except (ElementTree.ParseError, LookupError) as error:
        raise ValueError('Invalid paired GraphML snapshot') from error
    namespace = '{http://graphml.graphdrawing.org/xmlns}'
    graphs = graphml.findall(namespace+'graph')
    if graphml.tag != namespace+'graphml' or len(graphs) != 1 or graphs[0].get('edgedefault') != 'directed':
        raise ValueError('Invalid paired GraphML snapshot')
    nodes = [node.get('id') for node in graphs[0].findall(namespace+'node')]
    node_ids = set(nodes)
    if (any(not name for name in nodes) or len(node_ids) != len(nodes)
            or any(edge.get(key) not in node_ids for edge in graphs[0].findall(namespace+'edge')
                for key in ('source', 'target'))):
        raise ValueError('Invalid paired GraphML node or edge identity')
    verify_checkpoint(path, full=False)
    return str(path)
def checkpoint_inventory(frozen, root, arm):
    valid, incomplete = [], {}
    runtime = runtimes(frozen, root)[arm]
    candidates = (root/arm/'checkpoints').glob('global_step_*')
    for path in sorted(candidates, key=lambda item: (len(item.name), item.name)):
        try:
            checkpoint(root, arm, path, world_size=frozen['config']['budget']['gpus'], runtime=runtime)
        except (OSError, ValueError) as error:
            incomplete[path.name] = str(error)
        else:
            valid.append(path.name)
    return dict(checkpoints=valid, incomplete_checkpoints=incomplete)

def search_protocol(path, cell, frozen, root, arm, workspace):
    spec = search.manifest(read(relative(workspace, path)))
    config = frozen['config']
    if config.get('contextual') is None or config.get('design', {}).get('native'):
        raise ValueError('Search probes require a paired contextual rollout')
    from control.stage import OPERAND_MODES
    if config['contextual']['variant'] in OPERAND_MODES:
        raise ValueError('The search order probe requires a structural ordering condition')
    if spec['endpoint'] != config['search_url'] or spec['budget'] > config['budget']['max_turns']:
        raise ValueError('Use the declared retrieval service and a call budget within the rollout horizon')
    questions = (validate_official_row(row) for row in rows(Path(config['datasets']['validation'])))
    validation = {question_hash(question): question for question in questions}
    if not spec['prefixes'].keys() <= validation.keys():
        raise ValueError('Search probe questions must belong to the frozen validation split')
    from control.runtime import plan_from_searl
    for task, prefix in spec['prefixes'].items():
        plan_from_searl(validation[task], prefix['plan'])
    runtime = runtimes(frozen, root)[arm]
    paths = {key: Path(checkpoint(root, arm, relative(workspace, value),
        world_size=config['budget']['gpus'], runtime=runtime)) for key, value in spec['checkpoints'].items()}
    if int(paths['old'].name[12:]) >= int(paths['new'].name[12:]):
        raise ValueError('Old and new checkpoints must be in training order')
    actor = paths['new' if cell.startswith('new_') else 'old']
    bank = paths['bank']
    if not read(bank/'method_runtime/runtime.json').get('contextual'):
        raise ValueError('The probe bank has no contextual relation snapshot')
    return dict(spec, cell=cell, split='validation', bank_path=bank.relative_to(root/arm).as_posix(),
        checkpoint=search.revision(actor/'checkpoint.json'), bank=search.revision(bank/'checkpoint.json'),
        protocol_sha256=canonical_hash(spec)), str(actor)

def operand_protocol(frozen, current, split, mode, resume, environment_hash, source_manifest=None,
                     collect_source_traces=False, source_choices=False, source_lookup=None, witness_arm=None, witness_pool=None):
    from control.stage import BINDING_MODES
    config = frozen['config']
    if (config.get('contextual') or {}).get('variant') not in BINDING_MODES:
        raise ValueError('Operand probes require an explicit, recurrence or dataflow checkpoint')
    protocol = dict(format=OPERAND_PROBE_FORMAT, mode=mode, split=split,
        checkpoint_sha256=file_digest(Path(resume)/'checkpoint.json'),
        dataset_sha256=file_digest(Path(config['datasets'][split])),
        protocol_sha256=canonical_hash(frozen), environment_sha256=environment_hash,
        source_sha256=canonical_hash({key: current['fingerprints'][key]['sha256']
            for key in ('method_source', 'official_source')}))
    if source_manifest is not None:
        protocol['source_cases_sha256'] = canonical_hash(source_manifest)
    if collect_source_traces:
        protocol['collect_source_traces'] = True
    if source_choices:
        protocol['source_choices'] = True
    if source_lookup is not None:
        protocol['source_lookup'] = source_lookup
        protocol['source_lookup_budget'] = config['budget']['max_turns']
    if witness_arm is not None:
        protocol.update(witness_arm=witness_arm, witness_pool_sha256=canonical_hash(witness_pool),
            witness_tool_budget=config['budget']['max_turns'])
    return operand_probe(protocol)

def launch_spec(frozen, root, arm, *, stage="train", split="validation", resume=None, attempt="attempt"):
    if stage not in ('train', 'evaluate') or split not in ('validation', 'test'):
        raise ValueError('Declare a training or evaluation stage and its dataset split')
    if arm not in arms(frozen['config']):
        raise ValueError('Arm does not belong to this frozen study condition')
    if stage == "train" and split != "validation":
        raise ValueError("Training can monitor validation only; test is reserved for explicit final evaluation")
    config, budget = frozen["config"], frozen["config"]["budget"]
    token_budget = budget["max_turns"]*(budget["max_prompt"]+budget["max_response"])
    arm_root = root / arm
    ckpt = checkpoint(root, arm, resume, world_size=budget['gpus'], runtime=runtimes(frozen, root)[arm]) if resume else None
    if stage == "evaluate" and not ckpt:
        raise ValueError("Evaluation requires an explicit paired checkpoint")
    if stage == "train" and not ckpt and (arm_root / "checkpoints").exists() and any((arm_root / "checkpoints").iterdir()):
        raise ValueError("Existing checkpoints: specify --resume, never restart in-place")
    if stage == 'train' and ckpt:
        step = int(Path(ckpt).name[12:])
        if any(re.fullmatch(r'global_step_[1-9][0-9]*', item.name) and int(item.name[12:]) > step
                for item in (arm_root/'checkpoints').iterdir()):
            raise ValueError('Later checkpoints exist; preserve or relocate that branch before resuming an older step')
    env = dict(os.environ)
    env.update(MODEL_PATH=config["model"], TRAIN_FILES=json.dumps(config["datasets"]["train"]),
               VAL_FILES=json.dumps(config["datasets"][split if stage == "evaluate" else "validation"]),
               RESULT_DIR=str(arm_root / "checkpoints"), LOG_PATH=str(arm_root / "logs" / (attempt+".log")),
               PROJECT_NAME=config["run_id"]+"_"+arm, EXP_NAME=stage+"_"+attempt,
               SEARL_GPUS_PER_NODE=str(budget["gpus"]), PYTHON_BIN=sys.executable,
               MAX_PROMPT_LENGTH=str(budget["max_prompt"]), MAX_RESPONSE_LENGTH=str(budget["max_response"]),
               SEARL_SEARCH_URL=config["search_url"], RL_FACTORY_EMBEDDING_MODEL=config["encoder"],
               RL_FACTORY_ROOT=config['official_root'], SEARL_OFFICIAL_ROOT=config['official_root'], DYNAMIC_PROMPT='False',
               SEARL_ISOLATION_CONFIG=config["isolation_config"], SEARL_ISOLATION_RECEIPT=config["isolation_receipt"],
               SEARL_DYNAMIC_REGISTRY=str(arm_root / "runtime" / "registry.json"),
               PYTHONPATH=os.pathsep.join([str(HERE), config["official_root"]]),
               WANDB_DIR=str(arm_root / "wandb"))
    env['PYTHONHASHSEED'] = str(budget['seed'])
    params = {"data.train_batch_size": budget["batch_size"], "data.seed": budget["seed"],
              "data.max_prompt_length": budget["max_prompt"], "data.max_response_length": budget["max_response"],
              "data.keep_tail": budget.get('tail_policy') == 'keep',
              "actor_rollout_ref.actor.state_masking": True,
              "actor_rollout_ref.actor.optim.lr": budget["learning_rate"],
               "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": token_budget,
               "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu": token_budget,
               "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": token_budget,
              "actor_rollout_ref.rollout.seed": budget["seed"],
              "actor_rollout_ref.rollout.max_tokens": budget["max_response"],
              "actor_rollout_ref.rollout.max_model_len": budget["max_context"],
              "actor_rollout_ref.rollout.n": budget["rollouts"],
              "actor_rollout_ref.rollout.temperature": budget.get('temperature', .7),
              "actor_rollout_ref.rollout.top_p": budget.get('top_p', .98),
              "actor_rollout_ref.rollout.repetition_penalty": budget.get('repetition_penalty', 1.05),
              "actor_rollout_ref.rollout.val_kwargs.n": 1,
              "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
              "actor_rollout_ref.rollout.val_kwargs.temperature": 0.0,
              "actor_rollout_ref.rollout.val_kwargs.top_p": 1.0,
              "actor_rollout_ref.env.enable_thinking": False,
              'actor_rollout_ref.env.dynamic_prompt': False,
              "data.filter_overlong_prompts": False,
              "data.validation_shuffle": False,
              "actor_rollout_ref.rollout.max_turns": budget["max_turns"],
              "actor_rollout_ref.env.max_turns": budget["max_turns"],
              "actor_rollout_ref.env.runtime_config_path": str(arm_root / "runtime_config.json"),
              "actor_rollout_ref.env.evaluation_split": split,
              "trainer.nnodes": 1, "trainer.n_gpus_per_node": budget["gpus"],
              "trainer.total_epochs": budget["epochs"], "trainer.save_freq": budget["save_freq"],
              "trainer.test_freq": budget["validation_freq"], "trainer.resume_mode": "resume_path" if ckpt else "disable",
              "trainer.resume_from_path": ckpt, "trainer.val_only": stage == "evaluate",
              "trainer.validation_data_dir": str(arm_root / "evaluation" / split / attempt),
              "ray_init.namespace": config["run_id"]+"_"+arm}
    command = ["bash", "main_searl.sh"]+[f"++{key}={json.dumps(value)}" for key, value in params.items()]
    return command, env
def validate_accelerators(devices, gpus, *, h100=False):
    if type(gpus) is not int or gpus < 1 or type(h100) is not bool or not isinstance(devices, list):
        raise ValueError('Declare a positive integer GPU allocation and its device inventory')
    if len(devices) < gpus:
        raise ValueError('Fewer visible GPUs than the frozen protocol requires')
    if h100 and (gpus != 8 or len(devices) != 8):
        raise ValueError('The H100 study requires exactly eight visible actor GPUs')
    selected = devices[:gpus]
    for device in selected:
        if (not isinstance(device, dict) or not isinstance(device.get('name'), str) or not device['name'].strip()
                or type(device.get('memory')) is not int or device['memory'] <= 0):
            raise ValueError('GPU inventory needs a model name and positive memory bytes')
        if h100 and (not re.search(r'\bH100\b', device['name'], re.IGNORECASE)
                or 'MIG' in device['name'].upper() or device['memory'] < 75_000_000_000):
            raise ValueError('The matched study requires full-memory H100 GPUs, not another model or MIG slices')
    return deepcopy(selected)

def readiness(gpus, *, h100=False):
    if sys.platform != "linux":
        raise RuntimeError("Actual distributed launch requires the inspected Linux GPU host")
    missing = [name for name in ("torch", "ray", "vllm", "transformers", "pyarrow", "mcp", "sentence_transformers")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing training dependencies: {missing}")
    import torch
    devices = [{'name': torch.cuda.get_device_properties(i).name,
                'memory': torch.cuda.get_device_properties(i).total_memory}
               for i in range(torch.cuda.device_count())]
    try:
        validate_accelerators(devices, gpus, h100=h100)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
def environment_identity():
    import torch
    return {"python": sys.version, "packages": {name: importlib.metadata.version(name) for name in
            ("torch", "ray", "vllm", "transformers", "pyarrow", "mcp", "sentence-transformers")},
            "cuda": torch.version.cuda,
            "gpus": [{"name": torch.cuda.get_device_properties(i).name,
                      "memory": torch.cuda.get_device_properties(i).total_memory}
                     for i in range(torch.cuda.device_count())]}

def prepare(root, frozen, *, run=False):
    root = Path(root)
    protocol = root/'protocol.json'
    values = runtimes(frozen, root)
    # Validate every runtime before publishing any preparation artifact.
    for value in values.values():
        validate_runtime(value)
    planned = {protocol: frozen, **{root/arm/'runtime_config.json': value for arm, value in values.items()}}
    for value in planned.values():
        json.dumps(value, allow_nan=False)
    if root.exists() and not root.is_dir():
        raise ValueError('Experiment root must be a directory')
    if root.is_dir() and any(root.iterdir()) and not protocol.is_file():
        raise FileExistsError('Existing directory has no matching preparation protocol')
    for path, value in planned.items():
        if path.exists() and (not path.is_file() or read(path) != value):
            raise FileExistsError('Existing preparation artifact differs: '+str(path))
    missing = [path for path in planned if not path.exists()]
    for path in missing:
        if path != protocol and path.parent.exists() and (
                not path.parent.is_dir() or any(path.parent.iterdir())):
            raise FileExistsError('Missing runtime configuration in a nonempty arm; preserve its execution state')
    if run:
        for path in missing:
            write_new(path, planned[path])
    names = [path.relative_to(root).as_posix() for path in missing]
    return dict(prepared=run or not missing, reused=not missing,
        missing=[] if run else names, created=names if run else [], root=str(root),
        protocol_sha256=canonical_hash(frozen), gpu_started=False, claim=frozen['claim'])

@contextmanager
def allocation(root, workspace, identity, *, shared=False):
    payload = json.dumps(identity, sort_keys=True, allow_nan=False)
    locked = strict_json(payload)
    owned = []
    paths = ([workspace/'runs/.gpu.lock'] if shared else [])+[root/'.launch.lock']
    try:
        for path in paths:
            publish(path, payload)
            owned.append(path)
        yield
    finally:
        for path in reversed(owned):
            try:
                owner = read(path) if path.is_file() else None
            except (OSError, ValueError):
                continue
            if owner == locked:
                path.unlink()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "status", "train", "evaluate"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--config")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--resume")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument('--search-probe', help='Prepared fixed-prefix study manifest')
    parser.add_argument('--search-cell', choices=search.CELLS)
    parser.add_argument('--search-adoption', help='Select the new checkpoint branch from a disjoint calibration receipt')
    parser.add_argument('--operand-probe', choices=OPERAND_PROBE_MODES,
        help='Replay a frozen operand checkpoint with the chosen hint exposure')
    parser.add_argument('--source-probe', help='Annotated source pairs for source replay or lookup evaluation')
    parser.add_argument('--source-choices', action='store_true', help='Capture a matched three-arm source decision panel')
    parser.add_argument('--source-lookup', choices=SOURCE_LOOKUP_MODES, help='Evaluate the optional evidence lookup with matched budgets')
    parser.add_argument('--witness-arm', choices=WITNESS_POLICIES, help='Deploy one matched evidence bank on the locked test split')
    parser.add_argument('--collect-source-traces', action='store_true',
        help='Record structured call evidence from a hints-withheld evaluation')
    parser.add_argument("--run", action="store_true")
    parser.add_argument('--workspace', type=Path, default=Path('.'))
    args = parser.parse_args()
    if (args.search_cell and args.search_adoption) or bool(args.search_probe) != bool(args.search_cell or args.search_adoption) or (args.search_probe and
            (args.stage != 'evaluate' or args.split != 'validation' or args.resume or args.allow_test)):
        parser.error('Use --search-probe with one of --search-cell or --search-adoption for validation without --resume')
    if args.operand_probe and (args.stage != 'evaluate' or not args.resume or args.search_probe):
        parser.error('--operand-probe requires evaluate and its paired --resume checkpoint')
    if args.source_lookup and (args.operand_probe != 'deployed' or not args.source_probe or args.source_choices):
        parser.error('--source-lookup requires --operand-probe deployed and --source-probe')
    if args.witness_arm and (args.operand_probe != 'deployed' or args.split != 'test' or not args.source_probe
            or args.source_lookup or args.source_choices):
        parser.error('--witness-arm requires deployed test evaluation and independently sealed --source-probe cases')
    if args.source_probe and not (args.source_lookup or args.witness_arm) and args.operand_probe != 'withheld':
        parser.error('--source-probe requires --operand-probe withheld')
    if args.source_choices and not args.source_probe:
        parser.error('--source-choices requires --source-probe')
    if args.collect_source_traces and (args.operand_probe != 'withheld' or args.source_probe):
        parser.error('--collect-source-traces requires a separate --operand-probe withheld evaluation')
    workspace = args.workspace.resolve(strict=True)
    root = (workspace/args.root).resolve()
    protocol = root / "protocol.json"
    if args.stage == "prepare":
        if not args.config:
            parser.error("prepare requires --config")
        frozen = freeze(read(workspace/args.config), base=workspace)
        print(json.dumps(prepare(root, frozen, run=args.run)))
        return
    frozen = read(protocol)
    if args.stage == "status":
        print(json.dumps({"root": str(root), "claim": frozen["claim"], "arms": {arm: {
            **checkpoint_inventory(frozen, root, arm),
            "active_lock": (root / ".launch.lock").exists()} for arm in arms(frozen['config'])}}))
        return
    if args.arm is None:
        parser.error("train/evaluate require --arm; launch arms sequentially on shared GPUs")
    if args.arm not in arms(frozen['config']):
        parser.error('Requested arm does not belong to the frozen study condition')
    if args.stage == "train" and args.split != "validation":
        parser.error("Training may only monitor validation; use evaluate --split test --allow-test for final evaluation")
    if args.split == "test" and args.stage == "evaluate" and not args.allow_test:
        parser.error("Test remains sealed. Explicit --allow-test is required for final evaluation")
    current = freeze(frozen['config'])
    compatible = deepcopy(current)
    if args.search_probe or (args.operand_probe and not args.witness_arm):
        for key in ('method_source', 'official_source'):
            compatible['fingerprints'][key] = frozen['fingerprints'][key]
    if compatible != frozen:
        raise ValueError("Frozen code, model, data or fitted artifacts changed; create a new experiment")
    if read(root / args.arm / "runtime_config.json") != runtimes(frozen, root)[args.arm]:
        raise ValueError("Arm runtime configuration changed after freezing")
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    resume = str((workspace/args.resume).resolve()) if args.resume else None
    source_manifest = None
    witness_pool = None
    variant = (frozen['config'].get('contextual') or {}).get('variant')
    if args.operand_probe:
        from control.stage import BINDING_MODES
        if variant not in BINDING_MODES:
            parser.error('--operand-probe requires an operand-memory checkpoint')
    if args.source_probe:
        source_manifest = source_cases(read(relative(workspace, args.source_probe)))
        dataset = Path(frozen['config']['datasets'][args.split])
        prepared_from = source_manifest.get('preparation')
        if args.source_choices or args.source_lookup or args.witness_arm:
            from control.evidence import CONTRAST_BINDINGS, MATCH_ARMS, validate_match_pool, validate_witness_pool
            state = read(Path(resume)/'method_runtime/runtime.json')
            bank = state['registry']
            allowed = ('dataflow',) if args.source_lookup else ('witnesses',) if args.witness_arm else ('dataflow', 'witnesses')
            if (variant not in allowed
                    or bank.get('operands', {}).get('format') != CONTRAST_BINDINGS
                    or prepared_from is None or any('decision' not in case for case in source_manifest['cases'].values())):
                raise ValueError('Source diagnostics require the specified contrast bank and independently sealed decisions')
            if args.source_choices and 'operand_recurrence' not in bank:
                raise ValueError('Source choices require the paired Recurrence shadow')
            if args.witness_arm:
                origin = state['contextual']
                schedule = frozen['schedule']
                budget = frozen['config']['budget']
                steps = schedule['batches_per_epoch']*budget['epochs']
                expected_rollouts = frozen['split_audit']['datasets']['train']['rows']*budget['epochs']*budget['rollouts']
                if (origin['phase'] != steps or state['policy_step'] != steps
                        or origin['witness_totals']['rollouts'] != expected_rollouts):
                    raise ValueError('Use the final scheduled actor and training evidence checkpoint in both arms')
                witness_pool = origin['witness_pool']
                validate_witness_pool(witness_pool)
                if args.witness_arm in MATCH_ARMS:
                    if 'match_pool' not in origin:
                        raise ValueError('Use orderpilot with complete traces or train a new witnesses checkpoint')
                    validate_match_pool(origin['match_pool'])
                if args.witness_arm not in origin['witness_bank_hashes']:
                    raise ValueError('The selected bank was not published by this training checkpoint')
        if prepared_from is not None and (
                prepared_from['checkpoint_sha256'] != file_digest(Path(resume)/'checkpoint.json')
                or prepared_from['dataset_sha256'] != file_digest(dataset) or prepared_from['split'] != args.split):
            raise ValueError('Prepared cases belong to a different checkpoint or frozen split')
        scheduled = {question_hash(validate_official_row(row)) for row in rows(dataset)}
        if not source_manifest['cases'].keys() <= scheduled:
            raise ValueError('Source probe contains questions outside the frozen evaluation split')
    probe, adoption = None, None
    if args.search_probe:
        probe, resume = search_protocol(args.search_probe, args.search_cell or 'new_semantic', frozen, root, args.arm, workspace)
        probe['source_sha256'] = canonical_hash({key: current['fingerprints'][key]['sha256']
            for key in ('method_source', 'official_source')})
        if args.search_adoption:
            adoption = read(relative(workspace, args.search_adoption))
            scope = {key: probe[key] for key in search.ADOPTION_SCOPE if key != 'environment_sha256'}
            probe['cell'] = search.adopt(adoption, probe['prefixes'], scope)
            probe['adoption_sha256'] = canonical_hash(adoption)
    command, env = launch_spec(frozen, root, args.arm, stage=args.stage, split=args.split, resume=resume, attempt=attempt)
    preview = dict(run=args.run, arm=args.arm, stage=args.stage, command=command, qwen_updates=args.stage == 'train')
    if probe is not None:
        target = root/args.arm/'search'/probe['cell']/attempt
        probe_file = target/'protocol.json'
        command = [arg for arg in command if not arg.startswith(('++ray_init.namespace=', '++trainer.validation_data_dir='))]
        command.extend(('++actor_rollout_ref.env.search_probe_path='+json.dumps(str(probe_file)),
            '++ray_init.namespace='+json.dumps('search_'+attempt), '++trainer.del_local_ckpt_after_load=false'))
        env.update(SEARL_DYNAMIC_REGISTRY=str(target/'runtime/registry.json'),
            RL_FACTORY_SEARCH_CACHE_DIR=str(target/'runtime/searchcache'),
            LOG_PATH=str(target/'rollout.log'), WANDB_DIR=str(target/'wandb'))
        preview.update(command=command, search_report=str(target/'search.jsonl'), search_cell=probe['cell'])
        if adoption:
            preview['search_adoption_sha256'] = probe['adoption_sha256']
    if args.operand_probe:
        target = root/args.arm/'operands'/args.split/args.operand_probe/attempt
        probe_file = target/'protocol.json'
        command = [arg for arg in command if not arg.startswith(('++ray_init.namespace=', '++trainer.validation_data_dir='))]
        command.extend(('++actor_rollout_ref.env.operand_probe_path='+json.dumps(str(probe_file)),
            '++trainer.validation_data_dir='+json.dumps(str(target/'answers')),
            '++ray_init.namespace='+json.dumps('operand_'+attempt), '++trainer.del_local_ckpt_after_load=false'))
        env.update(SEARL_DYNAMIC_REGISTRY=str(target/'runtime/registry.json'),
            RL_FACTORY_SEARCH_CACHE_DIR=str(target/'runtime/searchcache'),
            LOG_PATH=str(target/'rollout.log'), WANDB_DIR=str(target/'wandb'))
        preview.update(command=command, operand_mode=args.operand_probe, operand_attempt=str(target))
        if source_manifest is not None:
            preview['source_cases'] = len(source_manifest['cases'])
            preview['source_choices'] = args.source_choices
            if args.source_lookup:
                preview['source_lookup'] = args.source_lookup
                preview['source_lookup_budget'] = frozen['config']['budget']['max_turns']
            if args.witness_arm:
                preview['witness_arm'] = args.witness_arm
                preview['witness_pool_sha256'] = canonical_hash(witness_pool)
        if args.collect_source_traces:
            preview['collect_source_traces'] = True
    print(json.dumps(dict(preview, log=env['LOG_PATH'])))
    if not args.run:
        return
    readiness(frozen["config"]["budget"]["gpus"], h100=frozen['config'].get('design') is not None)
    record = root / args.arm / "attempts" / (attempt+".json")
    identity = dict(pid=os.getpid(), attempt=attempt, arm=args.arm, root=str(root))
    with allocation(root, workspace, identity, shared=frozen['config'].get('design') is not None):
        environment = environment_identity()
        environment_hash = canonical_hash(environment)
        if adoption and adoption['scope']['environment_sha256'] != environment_hash:
            raise ValueError('Search adoption calibration belongs to a different evaluation environment')
        environment_file = target/'environment.json' if probe is not None or args.operand_probe else root/"environment.json"
        if environment_file.exists():
            if read(environment_file) != environment:
                raise ValueError("GPU/dependency environment changed between arms or attempts")
        else:
            write_new(environment_file, environment)
        if probe is not None:
            probe['environment_sha256'] = environment_hash
            write_new(probe_file, probe)
        if args.operand_probe:
            if source_manifest is not None:
                write_new(target/'sources.json', source_manifest)
            write_new(probe_file, operand_protocol(frozen, current, args.split, args.operand_probe,
                resume, environment_hash, source_manifest, args.collect_source_traces, args.source_choices, args.source_lookup,
                args.witness_arm, witness_pool))
        write_new(record, {"command": command, "stage": args.stage, "split": args.split,
                           "protocol_sha256": canonical_hash(frozen),
                           "resume": args.resume if probe is None else Path(resume).relative_to(workspace).as_posix(),
                           "environment_sha256": environment_hash})
        result = subprocess.run(command, cwd=frozen["config"]["official_root"], env=env, check=False)
        write_new(record.with_suffix(".result.json"), {"exit_code": result.returncode})
        if args.operand_probe and result.returncode == 0:
            exports = sorted((target/'answers').glob('*.jsonl'))
            if len(exports) != 1:
                raise ValueError('Operand probe requires exactly one validation export')
            write_new(target/'complete.json', dict(protocol_sha256=file_digest(probe_file),
                answers=exports[0].relative_to(target).as_posix(), answers_sha256=file_digest(exports[0]),
                outcomes_sha256=file_digest(target/'runtime/outcomes.jsonl'),
                questions=frozen['split_audit']['datasets'][args.split]['rows']))
        raise SystemExit(result.returncode)
if __name__ == "__main__":
    main()

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
