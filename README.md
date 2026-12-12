# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

**EvoCond** learns which accumulated tool relations benefit the current actor. Compatible tools share capability identities; their relation events retain the conditions under which they were observed. Each task reconstructs a combination proposal, and randomized tool-list presentation estimates its terminal benefit relative to the same actor's semantic execution. Actor updates preserve the evidence and start a new adoption evaluation.

We study **structural memory fatigue**: relation evidence keeps growing while its incremental execution benefit declines. Semantic and memory-guided execution can both improve, yet their relative advantage can reverse. A correct relation can remain reusable while its previous adoption preference becomes wrong for the improved actor. EvoCond preserves the evidence and re-estimates its influence on the current execution basis.

The original ordering experiments achieve state-of-the-art pass@1 performance in mathematical and multi-hop reasoning. The training configuration specifies **one server with 8 NVIDIA H100 SXM 80GB GPUs connected through NVLink/NVSwitch**, with random seeds **42, 52, 3047, and 3407**.

## Dataflow Memory

A trace can rule out a source even when it cannot identify one. Suppose three lookups A, B and C return IDs at the same path. On one question the consumed ID matches A and B. On another it matches A and C. Only A explains both calls under a stable copy rule. The `intersection` experiment keeps each match set intact. The agent receives the resulting reference as a suggestion and can ignore it.

A successful run can establish where a tool argument came from. Its chronological order also includes incidental actions. If a lookup produces an ID, an unrelated check runs, and a final tool consumes the ID, the reusable relation connects the lookup result directly to the final tool's argument. The same relation survives moving the unrelated check.

Two tools can return the same varying value because they share an input. A sequence of successful literal matches can leave both sources plausible. EvoCond records an alias when two compatible results at the same output path match the same argument. It records separation when both producers are present and only one result matches. An alias and a separation from different successful base questions qualify the winning source for a provisional hint against that specific rival. Both producers must precede the consumer decision. Direct input echoes supply neither witness.

A hint can cause the transfer that later appears to confirm it. EvoCond fixes provisional-hint visibility by training seed and base question, shared by every rollout and revisit of that question. When the frozen bank contains proposals, only the arm assigned to withhold provisional hints can supply new literal candidates or confirm links with actual transfers. The other arm still executes, supplies actor training feedback, and logs hint use. Both arms can seed the bank while it contains no proposals. Validation and test present the deployed hints and provide no memory updates.

The paired checkpoint retains a bounded set of pending source pairs and question fingerprints, so alias and separation evidence can arrive in different windows. Phase reports distinguish alias-only, separation-only, and same-question pending support. Stored links contain field paths and tool versions, with a rival identity for provisional comparisons. Older banks keep their original evidence format. Use a fresh study root for the separation rule. A true execution receipt records the actual transfer in a successful episode. The effect on task success is measured by the separate exposure test.

At execution, the actor sees the semantic tool list and optional references into its current results. A provisional hint requires the winning source and its rival to resolve to one call each, with different current values. Confirmed hints take precedence. Multiple eligible references to the same slot leave the slot unhinted, even when the references currently have equal values. The argument resolver dereferences the chosen call ID and JSON Pointer before applying ordinary input checks.

Ordinary binding resolves a source the caller has already specified. EvoCond learns where to suggest looking for that source. GTool uses dependencies to plan tool sequences. ToolGraph compiles a catalog-level dependency graph and uses it to score candidate actions, with its LLM estimator reading concrete arguments. EvoCond uses execution receipts to suggest a live operand while keeping the semantic ordering. Its bank is written from training only at the standard publication barrier. [GTool](https://proceedings.iclr.cc/paper_files/paper/2026/hash/715cf37ace0cb884530ab593eea6a50c-Abstract-Conference.html) · [ToolGraph](https://arxiv.org/html/2611.20569)

SEARL registers tools with subtask dependencies and traverses its graph to recommend tools for a new plan. EvoCond stores a producer version and output path together with a consumer version and argument slot. The actor can use that relation after unrelated calls have intervened, once the current episode has a compatible result. [SEARL, §3.4 and Appendix F](https://aclanthology.org/2026.acl-long.1125.pdf)

**A valid tool chain can still leave the decisive argument unresolved.** A single customer identifier can lead both an order lookup and a profile lookup to return an `id`. As the customer changes, both IDs can change, even across successful runs. ToolGraph probes whether a predecessor helps its chain, and ToolSpace checks whether entire workflows replay. A source substitution probe asks a narrower question at execution time. Given both results from the same prefix, does the consumer still satisfy the task criterion if it reads the other ID? EvoCond preserves evidence about which field was actually transferred, then tests the value of that choice separately from tool order and hint exposure. [ToolGraph](https://arxiv.org/html/2611.20569) · [ToolSpace](https://arxiv.org/html/2611.05036)

| Condition | What the actor receives |
|---|---|
| `searl` | The pinned SEARL tool graph and native actor cadence |
| `pace` | The same SEARL tool graph with the two-batch actor cadence |
| `evocond` | The original relation-ordering policy |
| `references` | Semantic tools and the explicit reference syntax |
| `explicit` | The same interface with hints learned from explicit transfers |
| `recurrence` | Confirmed hints and provisional hints from distinct literal values on two base questions |
| `dataflow` | Confirmed hints and provisional hints supported by alias and separation across base questions |

Run the existing `configs`, `prepare`, `train`, and `evaluate` stages with `--suite dataflow` on a fresh study root. Start every condition from the same weights and splits. Phase reports distinguish pending candidates, new proposals, confirmations, and write-eligible rollouts. The four-seed summary compares `dataflow` with `recurrence`, explicit-only learning, SEARL, and its cadence control. Each contrast covers the complete policy, including its candidate eligibility and trained actor. Read the hint coverage and source replay reports alongside pass@1 to locate any change. [run.py](run.py) · [summary.py](summary.py)

### Fixed-checkpoint dataflow evaluation

Choose one paired `dataflow` checkpoint for a seed using the ordinary validation selection procedure. Run the same split and checkpoint in each cell. All cells use semantic ordering, the same reference syntax and the same read-only memory snapshot. `withheld` hides all learned hints, `confirmed` shows only those verified by explicit transfers, and `deployed` additionally shows eligible proposals.

```bash
for mode in withheld confirmed deployed; do
  python -B experiment.py evaluate --root runs/study/dataflow/dataflow/seed42 \
    --arm teacher --resume runs/study/dataflow/dataflow/seed42/teacher/checkpoints/global_step_10 \
    --split validation --operand-probe "$mode" --run || break
done
```

Use the actual run root and selected checkpoint in place of the example. Final test uses the locked checkpoint and `--split test --allow-test`. Each attempt exports its answers, checkpoint and split fingerprints, and the first eligible prompt history and ordered-candidate fingerprints for each hint tier. Use the three answer exports in the standard judge manifest with condition labels `withheld`, `confirmed`, and `deployed`.

```bash
python -B binding.py operands --input "$withheld_attempt" --confirmed "$confirmed_attempt" \
  --deployed "$deployed_attempt" --judge "$judge_output"
```

The paths above refer to the completed attempt directories and the offline judge output. The primary contrasts cover every scheduled question. The first-eligible comparison also reports matched prefixes, cases without an opportunity, and mismatches. A reference match measures successful use of the suggested source. Scored answer pairs measure the benefit of offering it. The first-eligible subset describes where the guidance could be tested at the same decision, while the full-split comparison measures its deployment effect. [experiment.py](experiment.py) · [binding.py](binding.py)

### Same-type source substitution

#### Prepare reviewed cases from a frozen checkpoint

Reuse a completed attempt with a structured source trace. If a checkpoint and older answers are available, collect a fresh call ledger from those same saved weights. An answer export alone has no resolved argument, source-call, or decision-frontier record.

```bash
python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
  --split validation --operand-probe withheld --collect-source-traces --run
python -B binding.py mine --input "$trace_attempt" --output "$candidates" --run
```

Mining pairs two earlier successful calls that received an identical text or numeric input. It proposes same-type outputs for an observed consumer slot and retains both distinct-value pairs and equal-value controls. The packet shows source names, paths, and candidate values without assigning a correct source or including the consumer result, the model's hint, or the final answer. The miner caps each question at eight pairs of each kind and inspects up to 24 text or numeric input or output fields per call.

Review each retained distinct-value pair against an authoritative fixture or a separately prepared task reference. The reference JSON is keyed by the normalized question hash. For example, the question's object can contain `expected_order`, `other_order`, `account`, and `expected_shipping_order`. Prepare a separate gold review file that points to this reference by relative path and SHA-256. Each accepted review is keyed by the candidate hash from the packet.

```json
{
  "format": "evocond_source_gold_v1",
  "authority": "held-out fixture and independent task review",
  "truth": {"path": "fixture.json", "sha256": "<fixture SHA-256>"},
  "reviews": {
    "<candidate SHA-256>": {
      "correct_index": 0,
      "correct": "/expected_order",
      "decoy": "/other_order",
      "shared_input": {"paths": ["/customer", "/owner"], "truth": "/account"},
      "oracle": {"path": "/order_id", "truth": "/expected_shipping_order"}
    }
  }
}
```

The `correct`, `decoy`, and `truth` pointers address the question's reference object. The oracle `path` addresses the consumer result. `correct_index` selects one of the packet's two sources by zero-based position. Shared-input `paths` follow the packet's source order, so the reviewer can select the actual shared task input when both tools also share defaults. Keep exact JSON types in the reference. Sealing re-mines the original attempt, checks both values and the shared input against the independent reference, and freezes at most one reviewed pair per question. The seal includes the predecision ledger and the untouched arguments. Replay mismatches stay in the scheduled denominator.

```bash
python -B binding.py seal --input "$trace_attempt" --gold "$gold_review" --output "$cases" --run
```

The sealed case file is locked to the originating checkpoint and split. Keep distinct-value case results conditional on the annotated reachable subset. Equal-value controls quantify the ambiguity in the original traces and stay outside the substitution manifest. Freeze the model and selection rule before preparing final-test cases, and retain the main benchmark scores on the full split.

#### Run the source substitution

Annotate a question from the frozen split with the correct source, a same-type distractor, and an independent check on the consumer result. Use the normalized question SHA-256 and immutable version IDs. Occurrences are one-based within each tool version in the execution ledger, including registered creation calls. The consumer itself must be an ordinary call to an admitted isolated tool. The optional shared-input pointers identify the input field whose value the two producer calls must share.

```json
{
  "format": "evocond_source_probe_v1",
  "cases": {
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": {
      "consumer": {"tool_version": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "occurrence": 1, "argument": "order_id"},
      "correct": {"tool_version": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "occurrence": 1, "path": "/id"},
      "decoy": {"tool_version": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "occurrence": 1, "path": "/id"},
      "shared_input": {"correct": "/customer", "decoy": "/customer"},
      "oracle": {"path": "/order_id", "equals": "expected-order"}
    }
  }
}
```

Replace the example IDs and expected result with independently annotated values. Set `shared_input` to `null` for cases without a shared-input annotation. Use a result criterion from the task or fixture, such as a record ID or a verification flag. A value chosen after observing either replay cannot serve as the ground truth for that pair.

```bash
python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
  --split validation --operand-probe withheld --source-probe "$cases" --run
python -B binding.py sources --input "$completed_attempt"
```

The actor runs once. Both source values must be present before it chose the consumer call. After the episode, the evaluator repeats that exact tool version in isolation with its other resolved parameters fixed. The natural call must match one arm's value and its replay must reproduce the natural result. A scored pair is sensitive if only the annotated source satisfies the oracle and invariant if both satisfy it. The report separates hint choices on these two groups and counts what choosing the most recent of the same two sources would select. Equal values, missing calls, input mismatches and failed controls stay in the scheduled denominator with their status. The ordinary paired evaluation measures the effect of showing hints on whole-task success.

#### Match shared and disjoint inputs

Pass `--match-inputs` to both `binding.py mine` and `binding.py seal`. The miner adds distinct-value pairs where both producers have observed scalar inputs with no exact value in common. Both input lists must fit the scan limit. Set `shared_input` to `null` when reviewing a `disjoint` candidate and verify both sources and the consumer predicate against the independent reference as usual. Shared candidates retain the pointer-based check. Replay verifies the recorded input condition again.

The `sources` report matches sealed questions by producer and consumer versions, argument, value type, prefix length, and number of same-type output fields within the scan limit. Matching uses those attributes before consulting replay results. The report retains unmatched cases and shows the wrong-value difference among pairs where both substitutions establish a sensitive slot. The mining report gives candidate coverage over the full scheduled split. Input disjointness describes the two calls' observed arguments and leaves earlier common causes open.

### Matched source choices

Train `dataflow` from a fresh study root with this version. The checkpoint saves a Recurrence shadow bank alongside EvoCond. Both banks learn from the same write-eligible training episodes and predecision call frontiers. The shadow bank stays out of actor prompts. Earlier checkpoints without this bank can still run the ordinary source substitution test. The matched comparison requires the shadow bank from training.

Use the same checkpoint for trace collection, case sealing, and source replay. Add `--source-choices` to the sealed source replay. Run the offline scorer from the completed attempt after the actor releases its GPU allocation.

```bash
python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
  --split validation --operand-probe withheld --source-probe "$cases" --source-choices --run
python -B binding.py choices --input "$completed_attempt" --checkpoint "$checkpoint" \
  --tensor-parallel 1 --context 16384 --output "$choice_report" --run
```

The source choice command verifies the exact paired checkpoint. It merges the actor shards locally with the vendored verl converter and uses those weights for the ToolGraph-style scorer. The temporary merged model uses the report directory's disk and is removed when scoring exits. The score command without `--run` checks the attempt, eligible cases and model identity without loading the model. Use a new report file and set `--tensor-parallel` and `--context` to fit the scoring allocation.

### Equal-count evidence replacement

Collect hints-withheld validation traces and score their frozen answer export with judge arm `withheld`. Separately collect test traces, seal independent source cases, and complete the test substitution with `--source-choices`. Use one checkpoint, one execution configuration, and disjoint question IDs for both splits. The witness comparison reads these completed attempts and the validation judge directory.

```bash
python -B binding.py witnesses --input "$validation_trace_attempt" \
  --against "$test_source_attempt" --judge "$validation_judge" \
  --checkpoint "$checkpoint" --output "$witness_report" --run
```

For each fixed producer pair and consumer slot, both temporary banks receive two successful validation questions. They share one equal-value witness. One bank receives another equal-value witness, and the other receives a separating witness. The replacement is fixed by validation question hash. Both banks use the deployed proposal rules to choose on the same frozen test prefix. The report gives full-split and reviewed-case coverage, correct and wrong choices, abstentions, and families with competing separation directions. A recency baseline chooses the latest of the same two sources without using the witnesses. The diagnostic measures source-choice transfer conditional on the frozen validation evidence. It uses completed executions and runs without loading or updating model weights.

### Train and deploy equal-count witness banks

The `witnesses` suite trains one shared actor per seed from the configured initialization. Both banks use successful training rollouts from this run. The actor trains with common explicit references, and the paired literal proposals stay hidden. At each checkpoint barrier, the two banks share the same explicit links and train on two distinct base questions per eligible source pair. The `alias` bank receives two equal-value witnesses. The `separated` bank substitutes one separating witness for the second equal-value witness. The barrier saves the evidence pool, both bank fingerprints, and the cumulative training rollout and tool counts. Repeated rollouts of the same question contribute at most one witness to a source pair.

```bash
for stage in configs prepare train; do
  python -B run.py "$stage" --suite witnesses --seeds 42 --run || break
done
```

Use the final scheduled checkpoint from `runs/reproduction/witnesses/witnesses/seed42` for both deployments. With that checkpoint, collect hints-withheld test traces, mine and seal cases, then complete the hints-withheld substitution with `--source-choices`. All test commands use `--split test --allow-test`. These replays establish which slots are sensitive and record the frozen prefixes for comparing the learned banks.

```bash
for arm in alias separated; do
  python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
    --split test --allow-test --operand-probe deployed --source-probe "$cases" \
    --witness-arm "$arm" --run || break
done
python -B binding.py witnessfinal --input "$alias_attempt" --against "$separated_attempt" \
  --source-replay "$source_replay_attempt" --judge "$test_judge" --checkpoint "$checkpoint" \
  --output "$final_report" --run
```

Score the two deployed answer exports as `alias` and `separated` in one test judge manifest. The two arms share the trained checkpoint, semantic tool list, and per-episode tool and generation limits. The report verifies the saved banks and scheduled questions, compares source choices on identical replay prefixes, and reports paired pass@1 on the complete split. It also gives joint choice and task transitions on the independently verified sensitive cases. The two deployed executions can take different paths after receiving their respective hints. Run the same procedure separately for each declared seed. [run.py](run.py) · [experiment.py](experiment.py) · [binding.py](binding.py)

### Does a source rule survive a change in call order?

Suppose billing always runs after shipping, and the consumer always uses the billing ID. Even when the two IDs differ, the history supports both "use billing" and "use the later result." A new question on which billing runs first distinguishes these predictions. The order here is the executor's ledger order. Reversing two descriptions in the prompt leaves it unchanged.

Both `identity` and `consensus` learn from the same successful trajectories. A family fixes the consumer version, required slot, producer versions and output path. A separating observation records which producer ran earlier and which distinct value the consumer used. The learner considers families with such observations on at least two different questions. Equal returns, direct input echoes and repeated occurrences of a producer field supply no directional evidence. This comparison conditions on the observed argument matching one of the two values.

| Training observations | Identity policy | Consensus policy |
| --- | --- | --- |
| A always ran last and supplied the value | Choose A in either order | Choose A in the observed order and abstain in the unobserved order |
| Both orders occurred and A supplied the value in each | Choose A | Choose A |
| Both orders occurred and the later call supplied the value in each | Abstain | Choose the later call |
| The same order supports opposite sources | Abstain | Abstain |

The four candidate rules select A, B, the earlier call, or the later call. Consensus issues a provisional reference when every rule consistent with training selects the same current call. The actor keeps control of the tool argument. Both deployments retain the same explicit references and use the same family capacity and call budget.

### Scope of conflicting evidence

The four rules cover all deterministic mappings from two observed orders to two sources. A conflict in one order rules out every complete mapping. The `conditional` bank learns a separate decision for each order. It offers a reference when at least two distinct successful training questions in the current order support the same source and all recorded separating outcomes in that order agree. Repeating a question leaves the support for each source unchanged. A question with opposite outcomes in a given order records a conflict there. The other order retains its own evidence. Recommendations remain provisional because future tasks can differ within either order.

The `pooled` bank shares support across the two orders when both have been observed and every separating outcome in both orders selects the same producer. It counts the union of question IDs against the same minimum of two. For example, one question in each order can support the same reference. Repeating one question in both orders still supplies only one independent witness. When either order is unobserved or the orders disagree, the bank uses the per-order decision above. All banks use the same reference syntax. The pooling rule runs once when the bank is fitted.

| Comparison | Question |
| --- | --- |
| `identity` vs `consensus` | What changes when an order-specific decision can replace an unconditional source? |
| `consensus` vs `localized` (`min1`) | Does confining a conflict to its observed order recover useful guidance? Both use the same eligible families and can act on one separating question in the current order. |
| `localized` vs `conditional` (`min2`) | What does requiring a second independent question in the current order change in live execution? Both keep conflicts local. |
| `min1` vs `min2`, `min4`, `min8` | How much source coverage and error change as same-order support rises? The recorded observations and admitted families are fixed. |
| `consensus` vs `conditional` | What is the combined effect of changing the conflict scope and the minimum support? |
| `conditional` vs `pooled` | Can the same number of independent questions cover more source choices when both observed orders agree on a producer? |

**Existing traces.** Use the validation and test artifacts from the equal-count diagnostic above. A study judge manifest with a single `withheld` arm is accepted for validation. This pilot fits literal rules on successful validation questions and scores choices on untouched test prefixes without loading an actor.

```bash
python -B binding.py orderpilot --input "$validation_trace_attempt" --against "$test_source_attempt" \
  --judge "$validation_judge" --checkpoint "$checkpoint" --output "$order_report" --run
```

The pilot reports correct choices, wrong choices and abstentions for all four prespecified minimums on the same replay-sensitive test cases. It also reports the fraction of cases with a choice and the error rate among choices. The error rate is undefined for an arm with zero choices. The conflict breakdown separates disagreement in the current order from disagreement confined to the other order. The deployment minimum of two is fixed before test and the sweep is descriptive. Every point on the sweep uses the same family admission rule of at least two separating questions across both orders. The minimum of one varies support within an admitted family. The `agreement_pooling` section shows how the two banks differ on exactly the same prefixes and scores the additional recommendations.

**Learning from ambiguous copies.** The same `orderpilot` command also reports `full_prefix`. It reconstructs groups from successful validation traces. Each group fixes the consumer version, required argument, output path, scalar type and ordered list of compatible producer versions visible before the decision. A repeated producer at that path or a direct input echo excludes the group. Explicit references have their own receipts. Literal values that match none or all of the group contribute no evidence.

For question $q$, let $S_q$ be the intersection of its informative match sets across calls and rollouts. Each question contributes once. All three rules share the same retained groups and require support from at least two different questions.

| Rule | Source suggested |
| --- | --- |
| `singleton` | The unanimous source across calls with a unique match, supported by at least two questions. |
| `frequency` | The unique source appearing in the most question sets, with at least two votes. |
| `intersection` | The sole member of $\bigcap_q S_q$. |

When every question leaves several candidates and their intersection has size one, `complementary` measures what ambiguous observations add over unique matches. Frequency also selects that survivor. The sharper test is `conflict`. If three questions support A and a fourth excludes A, frequency can still recommend A. Read `conflict_frequency_to_intersection` for both wrong choices avoided and correct choices lost. The inference assumes a stable direct copy within the group. A value computed independently can fit the same observations.

All three rules and the earlier `conditional` control read the full prefix. A suggestion outside the independently reviewed pair counts as `other`, since only the two reviewed calls have outcome labels. The pilot reports matched suggestions on replay-sensitive cases. It requires the original traces because pair counts omit which alternatives appeared together.

**Full deployment.** Train the `witnesses` suite with this revision. Use its final checkpoint, hints-withheld source replay and sealed cases as above. The order banks are fitted from the same training pool at the training barriers. Compatible saved traces can supply the pilot. Each deployment arm requires its published bank. For older checkpoints, pass the attempts for the banks actually published and use the corresponding judge arm labels.

```bash
for arm in identity consensus localized conditional pooled; do
  python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
    --split test --allow-test --operand-probe deployed --source-probe "$cases" \
    --witness-arm "$arm" --run || break
done
python -B binding.py orderfinal --input "$identity_attempt" --against "$consensus_attempt" \
  --localized "$localized_attempt" --conditional "$conditional_attempt" --pooled "$pooled_attempt" \
  --source-replay "$source_replay_attempt" \
  --judge "$order_judge" --checkpoint "$checkpoint" \
  --output "$order_final_report" --run
```

Score the deployments together under the same arm labels used in the launch. Read full-split paired pass@1 with tool calls, measured tokens and elapsed time. Usage means use questions with observations in every arm for that metric and report missing counts. The deployment report counts joint changes in the realized parameter choice, the consumer predicate and whole-task success for each component contrast across reviewed questions, including unreached calls. The replay panel scores the same frozen prefixes for all banks alongside always taking the latest result. The `reversed_order` group contains families seen in one training order and encountered in the opposite order at test time. The balanced summary gives equal weight to both observed test orders within a family, then equal weight to each family represented in both orders. Its mean is null if none qualify. These strata describe naturally occurring orders. A causal effect of changing order would require executing both admissible orders from the same initial state.

### When should a frequent suggestion be withdrawn?

The `witnesses` run saves the surviving sources for each retained training question and group. At each checkpoint it publishes the three rules above alongside the pairwise `conditional` control. All four deployments share the actor, explicit links, training trajectories and call budget. The three group rules require the same ordered producers at inference and a value unique to the proposed source within that group. A checkpoint with only pair counts lacks the joint observations. Use complete traces for the pilot or train a new `witnesses` run for the four deployments.

Use the final checkpoint and the same sealed cases and withheld replay as above. Reuse the `conditional` attempt from `orderfinal` if these inputs match. In that case omit `conditional` from the loop.

```bash
for arm in frequency intersection singleton conditional; do
  python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
    --split test --allow-test --operand-probe deployed --source-probe "$cases" \
    --witness-arm "$arm" --run || break
done
```

Score the four answer exports in one `evocond_judge_manifest_v2` test manifest with the exact labels above. Set each attempt path to its completed evaluation directory. Set `match_judge` to the output directory of [judge.py](judge.py).

```bash
python -B binding.py matchfinal --input "$frequency_attempt" --against "$intersection_attempt" \
  --singleton "$singleton_attempt" --conditional "$conditional_attempt" \
  --source-replay "$source_replay_attempt" --judge "$match_judge" --checkpoint "$checkpoint" \
  --output "$match_report" --run
```

Read full-split paired pass@1 and call counts first. Only the withheld prefixes determine membership in `outcomes_by_evidence`. On `complementary` cases compare intersection with singleton. Within `conflict`, the `withdrawn` subset isolates suggestions that frequency makes and intersection withholds. Count both rescues and regressions. Live executions can diverge. The report tracks the argument value, consumer predicate and task outcome together, retaining unreached calls and changed decisions. Only the fixed-prefix comparison scores source identity directly. An empty subgroup has no accuracy estimate.

### ToolGraph-style scoring protocol

All three selectors receive the same two sources for one consumer slot. Recurrence and EvoCond apply their learned references to that pair. The ToolGraph-style $Q_{\mathrm{llm}}$ adapter reads the predecision history, prior results, tool contracts and the two resolved calls. It gives each call a 0–10 score in both candidate orders. Both passes must prefer the same source by `--score-margin` points (default 1). Ties, small margins and reversals are abstentions. Malformed scores or context overflow are counted separately. The report keeps missed and unaligned replays in the sealed-case denominator. For valid pairs, it reports correct, wrong and abstained choices separately on sensitive and interchangeable cases, plus per-question Recurrence-to-EvoCond transitions, paired accuracy intervals on sensitive cases and scorer cost.

ToolGraph's paper describes catalog probes and a graph-derived action prior. The adapter uses the same neutral tool prior for both candidates since they call the same tool. By default, catalog evidence is the exact field-name relation. Pass `--graph` to add a separately prepared catalog with frozen schema or probe evidence. The JSON object has `format: evocond_toolgraph_catalog_v1` and an `edges` array. Each edge contains `source` and `consumer` tool version hashes, the source JSON Pointer `path`, consumer `argument`, `confidence` in `[0, 1]` and a short `evidence` string. Freeze the catalog and score margin before final test. The scorer input excludes the annotated label, expected result, natural consumer outcome and replay scores. [ToolGraph, §3.3 and §5](https://arxiv.org/html/2611.20569v1)

### Evidence lookup before consumption

When two live sources leave a required operand ambiguous, EvoCond can suggest a third evidence tool before the consumer. The tool must already be visible, have an execution-confirmed link into that slot, declare an isolated read-only computation, and accept required typed arguments grounded in the two producers' shared inputs. An episode offers at most one lookup. Both a lookup and the intended consumer must fit the remaining tool and turn budget. With tied values, a distinct lookup result supplies an alternative source. With distinct values, the lookup can corroborate one of them. The actor chooses whether to call the tool or use the evidence.

Reuse the same Dataflow checkpoint and independently sealed cases from the source substitution workflow. Each arm retains the deployed operand hints, semantic retrieval rule, token and turn limits, and hard tool cap set by `max_turns`. At the first eligible prefix, `control` records the opportunity silently, `reminder` identifies the ambiguous slot and suggests gathering evidence, `route` adds the exact lookup call, and `guided` can add a checked reference after the lookup. The lookup consumes an ordinary actor action. The paired report verifies the first prefix, tool order, and shadow plan across the supplied arms.

```bash
for arm in control reminder route guided; do
  python -B experiment.py evaluate --root "$run_root" --arm teacher --resume "$checkpoint" \
    --split validation --operand-probe deployed --source-probe "$cases" --source-lookup "$arm" --run || break
done
python -B binding.py lookup --input "$control_attempt" --guided "$guided_attempt" \
  --reminder "$reminder_attempt" --route "$route_attempt" \
  --judge "$judge_output" --output "$lookup_report" --run
```

Score all completed answer exports with the existing judge manifest under the corresponding arm labels. Compare `route` with `reminder` for the value of the structure-selected call and `guided` with `route` for the additional checked reference. The report counts how often the checked reference actually changes the displayed hints. It pairs full-split pass@1, matched opportunities, and opportunities targeting the reviewed consumer and slot. For reviewed executions with unchanged surrounding arguments, it checks the actual consumer result against the sealed predicate, including outcomes reached with an unlabelled value. It reports calls, measured tokens and elapsed time, unavailable results, errors, and unreached consumers separately. Use the same frozen settings for the locked final test. [experiment.py](experiment.py) · [binding.py](binding.py)

## Architecture

```mermaid
---
config:
  block:
    padding: 26
  themeCSS: |
    path[marker-end] {
      stroke: #687a90 !important;
      stroke-width: 1.4px !important;
    }
    marker[id$="-pointEnd"], marker[id$="-pointEnd-margin"] {
      overflow: visible;
    }
    marker[id$="-pointEnd"] path, marker[id$="-pointEnd-margin"] path {
      fill: none !important;
      stroke: #687a90 !important;
      stroke-width: 1.4px !important;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
    marker[id$="-pointEnd"][refX="5"] path {
      d: path("M 0.8 1.4 L 5 5 L 0.8 8.6");
    }
    marker[id$="-pointEnd"][refX="6"] path {
      d: path("M 2.8 2.2 L 6 5 L 2.8 7.8");
    }
    marker[id$="-pointEnd-margin"] path {
      d: path("M 7.8 3.85 L 11.5 7 L 7.8 10.15");
    }
---
block-beta
    columns 1
    A["<b>1. Read the current task and state</b><br/>Identify shared capabilities and semantic candidates"]
    B["<b>2. Reconstruct tool ordering</b><br/>Read signed evidence from the published relation bank<br/>Form distinct semantic, structural, and fused lists"]
    C["<b>3. Select a list and execute</b><br/>The current-actor teacher presents one list<br/>Qwen3-4B plans and executes"]
    D["<b>4. Record the result</b><br/>Report terminal utility and full cost"]
    E["<b>5. Update during training only</b><br/>Within stage: compare teachers on held-out feedback<br/>At the stage boundary: publish relations,<br/>update the actor, and re-evaluate adoption"]
    A --> B
    B --> C
    C --> D
    D -.-> E
```

Capability compatibility, relation support, and adoption value answer different questions. Compatibility determines which implementations can share an identity. Conditional support generates an ordering proposal. Randomized presentation estimates whether that proposal improves the current actor's terminal utility relative to the semantic list. The teacher selects the presented list; the actor retains planning, tool-call, and argument decisions. Hard execution dependencies remain enforced for every list.

Three bottlenecks shape the design:

| Bottleneck | EvoCond decision | Matched evaluation |
|---|---|---|
| Shared capabilities can require conflicting combination preferences | Retain condition-feedback events and reconstruct the current relation | Preserve, erase, or shuffle conditions with the same events and candidates |
| Actor learning changes the value of previously useful guidance | Bind adoption credit to the receiving actor and execution snapshot | Cross old/new actors with old/new relation banks |
| Successful execution mixes actor competence with memory assistance | Learn incremental terminal utility against semantic presentation | Randomized actual payloads; paired rescues, harms, and full cost |

### Modules

| Module | Input and output | Responsibility | Implementation |
|---|---|---|---|
| Task condition interface | Visible task and state to subtask DAG and legal scope | Establish current dependencies before applying historical preferences | [subtasks.py](control/subtasks.py), [runtime.py](control/runtime.py) |
| Capability identity layer | Descriptions, interfaces, and behavior checks to canonical identities and versions | Reuse compatible functions while retaining separate conditional events | [identity.py](control/identity.py) |
| Conditional relation reconstructor | Current condition and compatible events to signed edges and directed roles | Recover the applicable combination evidence after capability merging | [relations.py](control/relations.py), [metric.py](control/metric.py), [mixing.py](control/mixing.py) |
| Combination proposer | Shared semantic candidates and current roles to distinct tool-list payloads | Turn relation support into the actual presentation choices | [mixing.py](control/mixing.py), [bandit.py](control/bandit.py) |
| Current-value teacher | Visible features and randomized episode receipts to an adoption distribution | Estimate terminal assistance beyond the current actor's semantic execution | [bandit.py](control/bandit.py) |
| Co-evolution coordinator | Paired actor, inventory, geometry, and teacher state to the next frozen window | Keep estimation and deployment on the same basis and re-evaluate adoption after updates | [stage.py](control/stage.py), [runtime.py](control/runtime.py) |

The encoder and low-rank metric implement conditional reconstruction; the reward head supports adoption estimation. The teacher controls tool-list presentation, while Qwen3-4B plans, creates tools, generates arguments, and executes. The coordinator maintains the version boundary between these responsibilities.

Within a frozen execution window, a preselected retrieval point receives one randomized list in an existing rollout. The completed episode supplies its utility; logged action probabilities support doubly robust value estimation. An accepted teacher update is used in the next window on the same actor and public inventory. At the co-evolution boundary, memory is published and the actor is updated, starting a new basis for adoption evaluation. Test evaluation freezes public memory and learning state.

### Key Contributions

- **Capability-relative relation adoption.** A single reuse framework preserves conditional evidence while learning its influence on the current actor.
- **Receiver-conditioned credit analysis.** Preference-sharing loss and credit-transport conditions explain why improving actors can still require opposite adoption decisions.
- **Learning from actual presentation.** One randomized point in an existing rollout identifies terminal assistance relative to the semantic list; frozen windows connect estimation to deployment.
- **Matched system and mechanism evaluation.** Full-system comparisons, condition-by-adoption controls, and actor-by-bank panels connect task performance to the three bottlenecks.

### Method and Equations

EvoCond separates the evidence used to propose a tool combination from the credit used to adopt it. A relation can remain applicable after the actor has learned to solve the task without its guidance. The implementation therefore retains condition-feedback events and evaluates actual tool lists against the same actor's semantic list.

**Conditional reconstruction.** For compatible historical samples, let $\omega_{hs}(c)$ combine the context kernel, age decay, and within-question normalization. The signed edge is

$$
w_{uv}(c)
= \frac{\sum_{h,s}\omega_{hs}(c)\,y_{hs}}
       {\kappa+\sum_{h,s}\omega_{hs}(c)}.
$$

[relations.estimate](control/relations.py) returns the signed numerator, conditional mass, effective support, and resulting edge weight. Samples from the same base question share its event weight. This quantity describes observed relation support; [mixing.py](control/mixing.py) uses it to propose lists, while the teacher learns their execution value.

**Current-actor adoption.** Action $a_0$ is the semantic payload among the distinct serialized lists. With terminal correctness $Y$, measured actor, tool, and retrieval cost $C$, fixed cost scale $C_0$, and penalty $\lambda_C$, the learning target is

$$
\begin{aligned}
R &= Y-\lambda_C\min\{C/C_0,1\}, \\
A_e(x,a) &= Q_e(x,a)-Q_e(x,a_0).
\end{aligned}
$$

At the one preselected randomized point, the logged probability $p_i(a)$ and an independently fitted reward head $m_i$ give

```math
\begin{aligned}
\widehat Q_i^{\mathrm{DR}}(a)
  &= m_i(x_i,a)
   + \frac{\mathbf{1}[A_i=a]}{p_i(a)}
     \bigl[R_i-m_i(x_i,a)\bigr], \\
\widehat A_i(a)
  &= \widehat Q_i^{\mathrm{DR}}(a)
   - \widehat Q_i^{\mathrm{DR}}(a_0).
\end{aligned}
```

[bandit.crossfit](control/bandit.py) constructs these semantic-centered targets, and [bandit.fit](control/bandit.py) optimizes the teacher. Folds are grouped by base question; [bandit.heldout_targets](control/bandit.py) uses a reward head fitted outside the evaluation questions. Payloads that serialize to the same list form one action, so nominal fusion weights cannot create extra evidence.

**Adoption update.** For frozen deployed teacher $T_e$ and candidate $\nu$, write their probability difference as $\Delta_i(a)$. The held-out contrast is

$$
\begin{aligned}
\Delta_i(a) &= \nu(a\mid x_i)-T_e(a\mid x_i), \\
Z_i &= \sum_a\Delta_i(a)\,\widehat A_i(a).
\end{aligned}
$$

Because $\sum_a\Delta_i(a)=0$, replacing centered advantages with uncentered DR values leaves the contrast unchanged. Phase reports expose both teachers' semantic-relative means in the adoption_evidence field and verify that their difference equals the reported mean contrast. Both means include every independent held-out base question, including zero contributions from unreached or collapsed choices. They estimate the marked-point effect under the frozen continuation.

For $N$ held-out questions and marking horizon $H$, the default studentized rule uses

$$
\begin{aligned}
G_L &= H\left(\overline Z-z_{1-\beta_e}\frac{s_Z}{\sqrt N}\right), \\
C_H &= (1+\lambda_C)H(H-1).
\end{aligned}
$$

[bandit.confidence](control/bandit.py) sets $\delta=0$ when evaluation is ineligible or $G_L\le0$. Otherwise, the step is $\min\{\delta_{\max},G_L/(2C_H)\}$, using $\delta_{\max}$ when $C_H=0$. The deployed teacher is the mixture

$$
T_{e,\delta}=(1-\delta)T_e+\delta\nu.
$$

The normal rule has asymptotic coverage; the separately configured Bernstein control uses its global finite-sample envelope. [stage.py](control/stage.py) deploys the accepted teacher only on the actor, bank, encoder, and geometry fingerprint used for that evaluation. A new execution basis starts with semantic presentation and new adoption feedback.

**Memory fatigue and credit transport.** On matched tasks and a fixed capability pool, [fatigue.panel](control/fatigue.py) measures structural lift $B_{ij}$ for actor $i$ and relation bank $j$. For paired task advantages $A_0,A_1$, [fatigue.transport](control/fatigue.py) also reports receiver-sharing loss:

```math
\begin{aligned}
B_{ij}
  &= J_{\mathrm{str}}(\pi_i,\mathcal H_j)
   - J_{\mathrm{sem}}(\pi_i,\mathcal H_j), \\
D_{\mathrm{recv}}
  &= \frac{|A_0|+|A_1|-|A_0+A_1|}{4}.
\end{aligned}
```

The old/new actor and bank cells separate actor change, bank change, and their interaction. Receiver-sharing loss is positive when the two actors prefer opposite presentations. The panel also reports the directional loss from carrying the old choice to the new actor, alongside rescues, harms, and full cost. These matched outcomes explain where credit changes; training still learns adoption from randomized current-window feedback.

## Project Structure

```text
EvoCond/
|-- control/       # Conditional memory, adoption, and execution controls
|-- flow/          # Dynamic tool execution and trajectory collection
|-- model/         # Policy and training support
|-- state/         # Tool memory and persistent execution state
|-- baselines/     # SEARL and EVOLT source adaptations
|-- configs/       # Experiment, isolation, and evaluation settings
|-- tests/         # CPU regression tests
|-- source.py      # Restore pinned runtime resources
|-- assets.py      # Download and verify model and dataset sources
|-- convert.py     # Convert declared source schemas into training splits
|-- experiment.py  # Freeze, train, resume, and evaluate an experiment
|-- run.py         # Launch the four eight-GPU seed configurations
|-- study.py       # Matched main and ablation conditions
|-- summary.py     # Aggregate complete four-seed test reports
|-- fatigue.py     # Inspect memory value and actor-by-memory controls
|-- test.py        # Run regression tests
```

## Requirements

- Linux with NVIDIA drivers and a CUDA-compatible [PyTorch installation](https://pytorch.org/get-started/locally/).
- **One server with 8 H100 SXM 80GB GPUs and NVLink/NVSwitch** for the distributed actor experiment.
- Python 3.10 or newer, [Ray](https://docs.ray.io/en/latest/), [vLLM](https://docs.vllm.ai/en/latest/), Transformers, [PyArrow](https://arrow.apache.org/docs/python/), and the dependencies of the bundled [SEARL runtime](https://github.com/circles-post/SEARL).
- An isolated tool-execution service, a Wikipedia retrieval service, and a separate final-scoring allocation.

Before reserving the server, inspect its GPU model and interconnect with:

```bash
nvidia-smi -L
nvidia-smi topo -m
```

Main and ablation launch preflight requires exactly eight visible H100 devices with at least 75,000,000,000 reported memory bytes per device. It rejects mixed GPU models, named MIG devices, and reduced-memory slices. Model and memory checks identify the actor allocation; the topology output identifies the NVLink paths. Keep search services outside the actor allocation.

The actor is [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B). Tool retrieval uses [e5-base-v2](https://huggingface.co/intfloat/e5-base-v2). The released native entry disables reward-model rollouts and uses its answer, format, and tool-call reward functions during training and online validation. Final benchmark scoring loads [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) through [judge.py](judge.py), after training or on another allocation. The upstream QwQ-32B configuration is inactive in this recipe.

## Installation

```bash
git clone https://github.com/wlz05/EvoCond.git
cd EvoCond
python source.py --run
python install.py --profile native
python install.py --profile native --requirements assets/deployment/requirements.txt
python install.py --profile native --requirements assets/deployment/requirements.txt --run
python -B test.py
mkdir -p outputs
```

Run [source.py](source.py) with `--run` after cloning or pulling source updates to restore the pinned configurations, prompts, package map, and native launch scripts. The bundled data, model, and output defaults are relative to the working directory of the corresponding launcher. The restore command refreshes recognized older bundled files and their verified source receipt, and preserves customized settings. Set `ANDROID_SDK_ROOT`, `NGINX_HOME`, or `VERL_SHM_ROOT` to override the corresponding optional system location. The command downloads no models or datasets.

Run commands from the repository root in a Linux shell. Place the exact dependency lock for the selected CUDA environment at `assets/deployment/requirements.txt` before the lock-specific commands. The initial native audit reads upstream dependency declarations; the next command checks the supplied lock, and `--run` installs it. Keep the repository root on `PYTHONPATH` when invoking the bundled baseline directly. The experiment launcher sets this automatically for its workers.

## Datasets

Training uses the mixed mathematical and reasoning tasks distributed as [Tool-star / Multi-Tool-RL-10K](https://huggingface.co/datasets/dongguanting/Multi-Tool-RL-10K). The data interface also accepts [ARPO-RL-Reasoning-10K](https://huggingface.co/datasets/dongguanting/ARPO-RL-Reasoning-10K).

| Benchmark | Task | Source |
|---|---|---|
| GSM8K | Grade-school mathematical reasoning | [GitHub](https://github.com/openai/grade-school-math) |
| MATH500 | Competition mathematical reasoning | [Dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) |
| AIME24 | Invitational mathematics | [SEARL paper](https://aclanthology.org/2026.acl-long.1125/) |
| HotpotQA | Multi-hop question answering | [GitHub](https://github.com/hotpotqa/hotpot) |
| 2WikiMultihopQA | Multi-hop question answering | [GitHub](https://github.com/Alab-NII/2wikimultihop) |
| MuSiQue | Compositional multi-hop reasoning | [GitHub](https://github.com/StonyBrookNLP/musique) |
| Bamboogle | Compositional question answering | [GitHub](https://github.com/ofirpress/self-ask) |

The primary metric is **pass@1 accuracy**, following [SEARL](https://aclanthology.org/2026.acl-long.1125/). Evaluation records also retain tool calls, execution cost, tokens, and elapsed time. Tool cost and model inference cost are reported separately.

## Data Preparation

The experiment proceeds from fixed source partitions to prepared Parquet inputs, seeded online training, validation-selected paired checkpoints, and final benchmark scoring.

```bash
python assets.py --root assets --assets datasets evaluation retriever judge --mirror --run
python convert.py --inspect-source assets/data/toolstar_rl10k/grpo_mix_train.parquet --input-format parquet
python convert.py --manifest assets/deployment/datasets.json
python convert.py --manifest assets/deployment/datasets.json --output assets/splits --run
```

### Partitions

The data recipe follows [SEARL, Sections 4.1 and 4.3](https://aclanthology.org/2026.acl-long.1125.pdf#page=6): Tool-star supplies the 10K RL training pool, and benchmark test membership follows [ARPO, Section 4.1](https://arxiv.org/html/2507.19849v1#S4.SS1). The [released SEARL entry](https://github.com/circles-post/SEARL/blob/main/main_searl.sh) assigns its processed files as follows:

| Role | Released source | Local experiment artifact |
|---|---|---|
| Training | `train_v4_plan_merged.parquet`, passed through `TRAIN_FILES` | `assets/splits/train.parquet` |
| Online validation | `qa_test_our_plan.parquet`, `test_math_v2_our_plan.parquet`, and `test_aime25_our_plan.parquet`, passed through `VAL_FILES` | `assets/splits/validation.parquet` |
| Final benchmark evaluation | The fixed ARPO benchmark test partitions used by SEARL | Frozen test exports named by the experiment and per-benchmark judge manifests |

Use the supplied partition memberships and record source versions, row counts, and checksums in `assets/deployment/datasets.json`. The released entry specifies validation files rather than a new split percentage. File roles follow `TRAIN_FILES` and `VAL_FILES`, including validation filenames containing `test`. An export into one file per role preserves the contributing rows and source identities. All conditions and seeds use the same prepared partitions.

The experiment audits actual questions and declared task groups across all three roles before launch. Upstream filenames and role declarations do not establish disjointness: validation exports containing final benchmark questions are rejected. Validation alone selects checkpoints; final benchmark feedback never updates the actor, relation bank or teacher. A grouped development holdout is an explicitly recorded adapted split, while the fixed benchmark evaluation membership is preserved.

### Preparation and Cache

[assets.py](assets.py) downloads versioned sources into `assets/data` and the requested retriever and final judge into `assets/models`. Supply the initial Qwen3-4B actor checkpoint separately; this download command does not create its cold-start SFT weights. The optional `wiki` download retrieves source archives; prepare the corresponding corpus and matching FAISS index for the retrieval service.

[convert.py](convert.py) prepares the declared inputs under `assets/splits`; `dataset_audit.json` records the source manifest, row counts, and output checksums. Keep that metadata with the Parquet files when moving the prepared directory. Conversion writes to a new output directory. If interrupted before the audit is published, preserve that partial directory and rerun into a fresh directory, then update the experiment's dataset paths to the completed export.

Use `mode: author_preprocessed` for one supplied author-preprocessed Parquet per role; the converter preserves its bytes. Set the experiment's `dataset_provenance` to the same mode. Use `mode: adapted_upstream` when mapping raw public data into the native schema, and record the field mapping in the manifest. Downloaded Tool-star sources and the author's processed training exports are separate preparation stages.

For a JSONL source with `question` and `answer` fields, an entry in `assets/deployment/datasets.json` has this form:

```json
{
  "format": "searl_dataset_manifest_v1",
  "mode": "adapted_upstream",
  "sources": [{
    "name": "custom_train",
    "path": "../raw/train.jsonl",
    "sha256": "<source-sha256-from-inspection>",
    "format": "jsonl",
    "split": "train",
    "source_split": "train",
    "source_uri": "<dataset-source-url>",
    "source_revision": "<immutable-release-or-commit>",
    "mapping": {"question": "/question", "answer": "/answer"},
    "data_source": "arpo",
    "ability": "reasoning"
  }]
}
```

Replace the source identity and pointers with inspected values, then add the validation and test entries. Paths use forward slashes relative to the manifest directory. The preparation command records the actual converted row counts; the experiment configuration names all three prepared roles.

The native Parquet loader uses the [SEARL/verl dataset path](baselines/SEARL-official/verl/utils/dataset/reinforcement.py): local files are read directly, remote files use the loader's local cache, and prompts are tokenized with the actor tokenizer. The loader cache defaults to `cache/verl/rlhf`; each experiment keeps its GraphRAG cache under its runtime directory. Training trajectories are generated online with the current actor and tool inventory. Reusing prepared input files does not reuse an earlier actor's rollouts. A paired checkpoint restores the data iterator along with the actor and memory state.

For additional task-grouped exports, [partition.py](partition.py) preserves declared benchmark membership by default and accepts explicitly requested grouped research splits. Group identifiers use NFKC normalization and trimmed text, so numeric `7` and text `"7"` identify the same group. All records are checked against the JSONL reader's limits before output begins. Each split streams into a temporary file with an incremental checksum and is published after the complete write; `split_manifest.json` follows the completed split files. After an interruption without that manifest, retain the partial directory and prepare a fresh export.

Arrange local artifacts as follows:

```text
assets/
|-- models/Qwen3-4B/
|-- models/e5-base-v2/
|-- models/Qwen3-32B/
|-- wiki/wiki-18.jsonl
|-- wiki/e5_Flat.index
|-- deployment/requirements.txt
|-- deployment/datasets.json
|-- deployment/isolation.json
|-- deployment/inspection.json
|-- splits/train.parquet
|-- splits/validation.parquet
|-- splits/test.parquet
```

### Execution Services

Set the following fields in `configs/contextual.json` before generating the study matrix:

| Field | Required artifact or service |
|---|---|
| `model` and `initialization` | Common initial Qwen3-4B weights and their pretrained or cold-start provenance |
| `encoder` | Local e5-base-v2 weights used by retrieval and conditional memory |
| `datasets` and `dataset_provenance` | The three completed Parquet roles and their matching preparation mode |
| `search_url` | The running Wikipedia service's `/retrieve` endpoint |
| `isolation_config` | Actual executor endpoint, deployment identity, and enforced execution limits |
| `isolation_receipt` | Matching, current deployment inspection receipt |

The [bundled retrieval server](baselines/SEARL-official/rag_server/retrieval.py) serves port 5003. Start it on its own allocation with the corpus and index built for the declared e5 encoder:

```bash
PYTHONPATH=. python baselines/SEARL-official/rag_server/retrieval.py \
  --index_path assets/wiki/e5_Flat.index \
  --corpus_path assets/wiki/wiki-18.jsonl \
  --retriever_model assets/models/e5-base-v2
```

This entry uses GPU FAISS and loads the encoder; provision its resources separately from the eight actor GPUs. Set `search_url` to an address reachable by all actor workers. A corpus and an index from different document orderings cannot be interchanged.

Provision the isolated executor before training. Use `configs/searl_isolation.example.json` as the configuration schema and record the real deployment in `assets/deployment/isolation.json`. The deployment operator supplies `assets/deployment/inspection.json` following [the receipt schema](control/isolation.py): its configuration hash, endpoint, deployment identity, inspector, validity interval, and checks describe the inspected running service. `prepare` validates this receipt; it does not start or inspect the service. The native launcher connects to the configured retrieval and execution services, while final scoring is a separate command.

An expired execution receipt, a broken retrieval service, or a malformed executor response stops collection. Invalid model-supplied tool arguments remain recoverable tool observations. A completed search with no matching documents is a valid empty result. Restore the inspected service before resuming from the last complete paired checkpoint; service outages do not supply tool-success evidence.

Runtime observations commit the invocation ledger, plan progress, recovery state, and proposal audit after all their checks succeed. A rejected receipt leaves those records unchanged. Each proposal audit is consumed once; a new attempt receives a new audit. Completed episodes retain their recorded outcome and reject further state updates. Cost receipts require actual token counts or measured elapsed seconds, with finite category totals and a finite whole-episode total. Teacher labels require the measured actor usage for their full episode, including trajectories that never reach the marked retrieval point.

An error while finalizing an episode, or an I/O failure while publishing a phase, stops further runtime updates, publication, and checkpoint creation. Preserve and inspect the failed attempt's partial records before replaying the affected window, then restore the last paired checkpoint in a fresh runtime. Existing phase reports are retained and require reconciliation before that phase can be published again. Validation failures detected before episode finalization leave its tentative learning records uncommitted and allow the receipt to be corrected.

## Reproducibility

`configs/contextual.json` specifies the eight-GPU experiment. `run.py` generates configurations for seeds **42, 52, 3047, 3407**, holding dataset partitions fixed. Every condition starts from the same initial Qwen3-4B checkpoint with an empty generated-tool inventory and the same built-in Python and search tools. Source, weights, data, deployment receipt, initialization stage, and execution settings are frozen before training.

The `initialization` section declares the starting checkpoint. To follow the [released SEARL entry](https://github.com/circles-post/SEARL/blob/main/main_searl.sh), set `initialization.stage` to `coldstart`, record the supplied SFT checkpoint in `initialization.source`, and point `model` to that Qwen3-4B checkpoint in every condition. The starter configuration also supports a declared `pretrained` comparison. Model architecture and weight fingerprints identify the common starting actor.

Preparation verifies the Qwen3-4B architecture and weight contents. The model directory name is a location, not its identity. The frozen protocol records the prepared training count, epoch count, tail handling, actor updates, and teacher evaluation opportunities. `main/searl`, `main/pace`, and `main/evocond` name the three system conditions; `ablation/semantic` is the semantic presentation control.

Preparation and launch derive the schedule from the same frozen training-row count, batch size, epoch count, and tail policy. Launch checks the recorded window sizes and confidence allocation before starting any condition. Keep the same configuration and command-line overrides for `configs`, `prepare`, `train`, and `evaluate`; changing the training budget requires a new study root.

### Confidence Allocation

`prepare` derives `maximum_windows` from the complete training schedule before collection. With 10,000 training questions, batch size 384, one epoch, and two batches per stage, the schedule has 27 collection batches, 14 actor updates, and 13 teacher evaluation opportunities. The final stage contains 16 questions and closes at the epoch barrier without an additional teacher evaluation. Within each independent training run, a total beta of 0.05 gives beta 0.05/13 per evaluation; the normal critical value is approximately 2.665. Actual prepared training counts determine the allocation after filtering and splitting.

For stage width greater than one, each non-boundary batch reserves an evaluation slot. A short final stage ends at its epoch boundary; a single-batch tail has no teacher evaluation before that boundary. With stage width one, every batch reserves a slot. Multi-epoch schedules count all epochs. Missing support, insufficient hold-out data, or a rejected proposal does not reduce the predeclared denominator. Runtime accounting uses evaluation slots rather than collection-phase numbers, and checkpoint recovery continues the same allocation.

Inspect a measured update using its exact frozen protocol and phase report:

```bash
python calibrate.py \
  --config runs/reproduction/main/evocond/seed42/protocol.json \
  --phase runs/reproduction/main/evocond/seed42/teacher/runtime/phases/phase0.json
```

For a raw configuration, supply the prepared training count to resolve the same schedule. Add `--simulate` for the independent synthetic scenarios:

```bash
python calibrate.py --config configs/contextual.json --questions 10000 --size 192 --simulate
```

`heldout_advantages` retains every held-out base question, including zero-contribution observations. Calibration checks the phase's recorded `confidence_protocol`, hold-out identities, and count before recomputing its bounds. A report without the original advantages cannot be reconstructed from its accepted-update summary. Historical frozen protocols retain their original allocation; preparing a new study resolves the current schedule and creates a new protocol. The normal rule reports asymptotic coverage; the Bernstein control uses its bounded-score assumptions for finite-sample coverage.

## Main Experiments

| Condition | Retrieval and memory | Actor update cadence |
|---|---|---|
| `searl` | Pinned SEARL tool graph and tool-anchored credit | Every collected batch |
| `pace` | Same native graph and credit | Every two batches |
| `evocond` | Full conditional memory and adoption teacher | Every two batches |

`pace` isolates the actor update cadence; its graph keeps the SEARL update path. All conditions share actor initialization, data order per seed, tools, isolation, reward functions, and generation budgets. The semantic-only control belongs to the ablation suite; `searl` uses the native tool graph.

```bash
python run.py configs --suite main --run
python run.py prepare --suite main --run
python run.py train --suite main --run
python run.py status --suite main
```

These commands train each condition and seed sequentially on the same eight GPUs. `--conditions evocond --seeds 42` selects one job. Without `--run`, configuration and training commands print their plans. A shared GPU lock prevents a second condition from starting on the same allocation.

Repeat the same `configs` or `prepare` command after an interrupted preparation. Matching complete artifacts are reused and missing configurations are filled in; differing artifacts stop preparation. A missing runtime configuration inside an arm that already contains execution state requires recovery of that original configuration before launch.

### Training Sampling

The [native sampler](baselines/SEARL-official/verl/trainer/train.py) shuffles the fixed training rows without replacement using the job seed. One epoch visits the training partition once; each selected base question generates eight online rollouts. Conditions with the same seed receive the same question order. SEARL's tool-anchored credit and EvoCond's adoption learner operate on those collected trajectories.

The collection batch is 384 base questions, with eight rollouts per question: 3072 trajectories per full collection batch. Eight GPUs divide the question batch into 48 questions per GPU. Full two-batch windows contain 768 questions and 6144 trajectories. The final batch and final short window are retained. For 10,000 training questions this gives 27 collection batches and a final single-batch window of 16 questions. The frozen protocol records actual window sizes and update calls. The training hyperparameters follow SEARL's paper Table 2; hardware is adapted from its H200 allocation to the single-server eight-H100 configuration.

## Ablation Experiments

| Condition | Change from full EvoCond |
|---|---|
| `semantic` | Present semantic retrieval only |
| `pooled` | Erase relation conditions and use fixed fusion, alpha = 0.5 |
| `global` | Erase context conditioning from relation evidence; retain the learned teacher |
| `identity` | Remove learned identity alignment; retain conditional reading and the teacher |
| `fixed` | Replace learned adoption with fixed fusion, alpha = 0.5 |
| `raw` | Replace the learned context projection with raw context distance |

```bash
python run.py configs --suite ablation --run
python run.py prepare --suite ablation --run
python run.py train --suite ablation --run
python ablation.py --suite statistics
```

Each training ablation restarts from the common actor checkpoint and its own empty inventory. The `statistics` suite contains full EvoCond, the combined raw conditional bandit control (`simple`), and the confidence-bound-only control (`bernstein`). Fixed-actor, fixed-memory mechanism evaluation is separate from these independently trained systems. The complete comparison protocol is in [the experimental protocol](#experimental-protocol).

## Memory Fatigue

Each contextual training phase records the inventory used for retrieval, the pending publication inventory, and a randomized estimate of nonsemantic tool-list value relative to the semantic list. The estimate includes all preselected base questions and separates terminal success lift, clipped cost lift, and net utility. It uses the logged probabilities with a fixed reward midpoint, adding no reward head or adoption threshold.

```bash
python fatigue.py --root runs/reproduction/main/evocond/seed42/teacher/runtime \
  --output outputs/memoryvalue.json
python fatigue.py --panel assets/deployment/fatigue/seed42/panel.json \
  --output outputs/fatigue42.json
python fatigue.py --panels \
  assets/deployment/fatigue/seed42/panel.json \
  assets/deployment/fatigue/seed52/panel.json \
  assets/deployment/fatigue/seed3047/panel.json \
  assets/deployment/fatigue/seed3407/panel.json \
  --output outputs/fatiguesummary.json
```

The trace command summarizes completed training windows. The panel commands analyze exported frozen evaluations with old/new actors crossed with old/new relation banks, using common tasks, capabilities, budgets, and a fixed structural presentation rule. They separate actor, relation-bank, and interaction effects; optional adopted outcomes measure the current teacher's recovery separately. Four-seed aggregation uses independent training runs as its uncertainty unit. Prepare the measured cell files and `configs/fatigue.example.json` as specified in [the experimental protocol](#experimental-protocol). The existing DR teacher and deployment rule govern training; diagnostic outputs do not change the policy.

Each panel cell reports `paired_success`: observed rescues, harms, unchanged successes, and unchanged failures. Conditional rescue and harm rates retain their opportunity counts. The panel also reports `clipped_cost_lift`, making the net-utility change traceable to success changes and the exact cost scale used by the reward.

For each fixed bank, `receiver_transfer` compares the old and new actors on the same ordered tasks. It reports relative-value changes, both directions of strict preference reversal, source/target ties, the loss from carrying the old observed choice forward, and the equal-weight loss of sharing one observed choice between receivers. Source ties select semantic presentation. These are retrospective diagnostics of the measured panel; randomized held-out adoption evaluation supplies deployment evidence. Four-seed summaries keep each seed's values and use training runs as the uncertainty unit.

## Evaluation

### Validation and Checkpoint Selection

Training begins with validation, following the [released SEARL entry](https://github.com/circles-post/SEARL/blob/main/main_searl.sh). Its defaults validate every five collection steps and set `save_freq=0`. The eight-GPU recipe in this repository sets both `validation_freq` and `save_freq` to two collection batches, matching its actor-memory barriers. Validation runs through the native reward path; candidate checkpoints retain the paired actor and memory snapshot used for that validation.

```bash
python run.py evaluate --suite main --conditions evocond --seeds 42 \
  --resume runs/reproduction/main/evocond/seed42/teacher/checkpoints/global_step_27 \
  --split validation --run
```

For each condition and seed, choose the saved candidate with the highest declared validation score on the fixed validation partition. Native `val-core` metrics use `acc` when available and `reward` otherwise; keep the scoring route and aggregate selection metric the same across conditions. Record the selected paired checkpoint in `configs/checkpoints.example.json` or a study-specific map with the same schema. The runner uses that explicit selection. `global_step_27` is a checkpoint-path example for a 10,000-question schedule; replace it with the selected saved step reported by `status`.

The checkpoint map restored by [source.py](source.py) at `configs/checkpoints.example.json` contains the three main conditions for seed 42. Use `--seeds 42` with that map, or extend it to the exact selected seed/condition grid. Judge and result manifest paths are relative to the manifest file, not the shell's working directory. Set the real file checksums before running either manifest.

### Final Benchmark Test

Run the selected checkpoint map on the fixed test partitions:

```bash
python run.py evaluate --suite main --seeds 42 \
  --checkpoints configs/checkpoints.example.json --split test --allow-test --run
```

Evaluation uses one greedy rollout per scheduled question, a frozen tool inventory, and task-private newly created tools. Failure, timeout, and missing prediction count as zero in the v2 judge manifest; duplicates and unaligned identities are rejected. Final scoring follows [SEARL, Section 4.4](https://aclanthology.org/2026.acl-long.1125.pdf#page=6): Qwen3-32B judges binary correctness, the answer parser extracts the final answer, and the reported metric is pass@1 accuracy.

```bash
python judge.py --manifest assets/deployment/judge.json \
  --official-root baselines/SEARL-official --model assets/models/Qwen3-32B \
  --tensor-parallel 8 --output outputs/judging --run
python summary.py --manifest assets/deployment/results.json --output outputs/summary.json
```

Use `configs/judge.example.json` for the actual study labels and `configs/results.example.json` for aggregation. These examples are restored by [source.py](source.py). The scoring command distributes Qwen3-32B across eight GPUs; run it after releasing the actor allocation or on a separate allocation. [summary.py](summary.py) reports per-benchmark mean and sample standard deviation over the four training seeds, plus macro and question-weighted summaries. A complete test denominator is required in every condition.

For interrupted training, select one condition and seed and pass its paired checkpoint explicitly:

```bash
python run.py train --suite main --conditions evocond --seeds 42 \
  --resume runs/reproduction/main/evocond/seed42/teacher/checkpoints/global_step_20 --run
```

Replace the example step with a paired checkpoint in the `status` output's `checkpoints` list. `incomplete_checkpoints` lists rejected candidates and their reasons. Checkpoints bind actor weights, optimizer and data position, tool graph, registry, and adoption state. Training cannot resume an older step while later checkpoint paths remain in the same branch. Preserve and move those later artifacts outside that branch before replaying an interrupted window; evaluation can use an earlier validation-selected checkpoint without changing later checkpoints. Existing frozen runs retain their original configuration; a changed source or protocol uses a new study root. Judge, summary, and fatigue commands preserve existing output paths; choose a new output name for another report. The judge output's parent directory must exist.

Resume on the same eight-device world size and keep all rank shards together with `data.pt`, `method_runtime`, and `checkpoint.json`. The trainer publishes this commit record after writing the model, optimizer, scheduler/RNG, iterator, and memory files. It records each member's size and SHA256, then atomically advances the latest-step pointer. A directory without the commit record remains incomplete.

A paired save refuses an existing step directory before writing any rank. Keep an interrupted directory for inspection and move it outside the active checkpoint branch before replaying that step; neither a complete checkpoint nor partial recovery evidence is overwritten.

Preflight parses the paired GraphRAG cache and directed GraphML snapshot, checks node and edge identities, verifies every member's size, and hashes the iterator and memory files. Immediately before native restore, the loader verifies every recorded checksum, including all eight ranks, before loading checkpoint tensors into the workers. This catches same-size shard corruption and sidecars copied from another snapshot. Missing iterator state stops paired recovery. Checksums establish stored-byte integrity; the native loader still deserializes and validates the tensor states.

The complete-checkpoint record applies to runs prepared with this source version. Keep earlier runs with their original frozen source and protocol; do not create a new commit record to relabel an old checkpoint. Resuming a checkpoint that already completed the scheduled training steps performs no extra collection or optimizer update. Explicit validation and test evaluation still run normally.

After updating the checkout, run `python source.py --run` before preparing a new study root. It refreshes a recognized source receipt only when all maintained native files match the reviewed versions, while preserving existing experiment configurations.

GraphRAG rebuilds embeddings, lexical indices, communities, and summaries from the restored tool inventory. Execution history replaces the prior history, and cache tool/community identities must match that inventory. Removed tools cannot survive through old embeddings or co-occurrence entries. If tool descriptions contain no lexical features, semantic retrieval remains available.

## Experimental Protocol

### Method Questions

EvoCond's method chain is capability sharing, conditional proposal reconstruction, current-actor adoption, and renewed evaluation after co-evolution. The mechanism study follows the same order:

| Question | Matched comparison | Observation |
|---|---|---|
| Which historical distinctions change the current ordering? | Preserve, erase, or permute condition-feedback links with the same actor, tool versions, event counts, candidate pool, and budget | Actual lists, ordering choices, and paired terminal utility |
| Does a supported proposal help the current actor? | Randomize actual lists at a preselected point and continue under the same frozen execution policy | Incremental terminal utility relative to the semantic list, full cost, and subsequent calls |
| Does adoption value transfer after co-evolution? | Cross old and new actors with old and new relation banks, keeping capability identities and versions fixed; compare old and re-evaluated adoption on each current basis | Receiver and bank effects, retained rescues, observed harms, and cost |

Vary relation scale and condition heterogeneity separately. More edges or events alone do not identify the cause of a performance change. Historical relation support and randomized adoption utility have separate feedback records. These fixed-execution mechanism comparisons complement the independently trained main and ablation conditions below.

### Shared Setup

All main and training-ablation configurations specify one eight-H100 SXM 80GB server with NVLink/NVSwitch, Qwen3-4B in non-thinking mode, and seeds 42, 52, 3047, 3407. Each seed uses the same data order across conditions. Data partitions do not change with training seeds. Checkpoint content, rather than its directory name, identifies the common starting actor. Declare `pretrained` or `coldstart` in `initialization`; a cold-start checkpoint is shared by all conditions.

| Training parameter | Default |
|---|---|
| Actor | Qwen3-4B, non-thinking (`enable_thinking=False`) |
| Nodes / GPUs per node | 1 / 8 |
| GPU / interconnect | H100 SXM 80GB / NVLink and NVSwitch |
| Global collection batch | 384 base questions |
| Rollouts per question | 8 |
| Maximum interaction turns | 6 |
| Prompt / response limit | 4096 / 2048 tokens |
| Total context limit | 32768 tokens |
| Temperature / top-p | 0.7 / 0.98 |
| Repetition penalty | 1.05 |
| Learning rate | 1e-6 |
| Training epochs | 1 |

Tool-output tokens are excluded from policy loss. The native tool environment, permissions, retrieval endpoint, reward route, and timeout rules are common execution inputs.

The training hyperparameters follow [SEARL, Appendix C and Table 2](https://aclanthology.org/2026.acl-long.1125.pdf#page=13), including global batch 384. Its [released entry](https://github.com/circles-post/SEARL/blob/main/main_searl.sh) defaults to batch 256; the launcher explicitly overrides it with 384 and selects one node with eight GPUs. Other native execution settings remain inherited: tensor parallel size 1, dynamic batching, PPO minibatch and per-GPU microbatch size 1, gradient checkpointing, actor/reference parameter offload, optimizer offload, and rollout GPU memory utilization 0.9. The vendored entry remains pinned and unchanged.

Edit `budget` in a repository-relative `--config` JSON, or use `run.py` overrides: `--batch-size`, `--rollouts`, `--epochs`, `--max-prompt`, `--max-response`, `--max-context`, `--max-turns`, `--learning-rate`, `--temperature`, `--top-p`, and `--repetition-penalty`. `--model` selects a repository-relative Qwen3-4B checkpoint. For example:

```bash
python run.py configs --root runs/h100 --max-prompt 4096 --max-response 2048 --run
python run.py prepare --root runs/h100 --max-prompt 4096 --max-response 2048 --run
python run.py train --root runs/h100 --max-prompt 4096 --max-response 2048 --run
```

Use the same config and overrides at every stage. Generation and turn overrides also update the contextual rollout count and horizon. Prompt/response limits reach both `MAX_PROMPT_LENGTH`/`MAX_RESPONSE_LENGTH` and native `data.max_prompt_length`/`data.max_response_length`; rollout output length is explicitly capped at the response limit. Actor, reference, and rollout log-probability token budgets use SEARL's rule `max_turns * (max_prompt + max_response)`: 36864 tokens per GPU with the default settings. `source.py --run` restores the new starter defaults for missing files and preserves existing customized settings. When updating an existing checkout, set its config batch to 384 explicitly. Changed configurations use a fresh run root and never overwrite historical frozen protocols.

### Main Comparison

| Label | Memory and retrieval | Actor update calls per full two-batch interval |
|---|---|---|
| `searl` | Native tool graph and tool-anchored credit | 2 |
| `pace` | Native graph and credit, actor cadence control | 1 |
| `evocond` | Conditional relations and learned adoption | 1 |

SEARL and EvoCond each maintain a private inventory generated by their own training trajectories. `pace` changes actor update cadence while preserving the native graph update path. The main comparison measures the complete learned systems. The cadence control separates a change in actor optimization rhythm from a change in retrieval memory. Collection calls, actual update calls, generated trajectories, tokens, wall time, and memory usage are distinct budget fields.

With all three main conditions present, [summary.py](summary.py) reports `system_comparison`: `total` is EvoCond minus SEARL, `cadence` is pace minus SEARL, and `matched_cadence` is EvoCond minus pace. The last two add to the total for each benchmark and seed. These comparisons describe independently trained systems; the frozen mechanism panels below evaluate individual decisions.

`main/searl` uses the native graph; `ablation/semantic` supplies the semantic-reading control. Job names are frozen in `matrix.json` and each job's `protocol.json`.

### Training Ablations

| Label | Intervention | Preserved components |
|---|---|---|
| `evocond` | Full reference | All components |
| `semantic` | Semantic-only presentation | Tool admission and common execution |
| `pooled` | Context-erased statistics and fixed alpha 0.5 | Identity alignment and execution budgets |
| `global` | Context-erased relation statistics | Identity alignment, adoption teacher, budgets |
| `identity` | No learned identity projection | Conditional evidence, adoption teacher, budgets |
| `fixed` | Fixed alpha 0.5; no teacher fitting | Conditional evidence and identity alignment |
| `raw` | Raw context distance; no learned context projection | Identity alignment and adoption teacher |

These experiments independently train actor and memory from the common starting checkpoint. Their final inventories are outcomes, not matched covariates. For a fixed-actor mechanism comparison, separately freeze the same actor, memory bank, candidate pool, task order, and token budget, then replace only the target retrieval or adoption decision. Do not interpret independently retrained systems as same-prefix interventions.

The core comparison crosses the evidence representation with the adoption rule:

| Relation evidence | Fixed alpha 0.5 | Learned current-value adoption |
|---|---|---|
| Context-erased | `pooled` | `global` |
| Conditional | `fixed` | `evocond` |

Each row tests adoption with a fixed evidence rule; each column tests conditional evidence with a fixed adoption rule. With all four labels present, `summary.py` adds `conditional_adoption`: the four simple effects, each factor's effect averaged over the other factor, and the interaction `evocond - fixed - global + pooled`. Coefficients and per-seed estimates are included. Differences use accuracy fractions; multiply by 100 for percentage points. These are contrasts between independently trained systems. Compare against `semantic` to measure retained assistance and against `simple` to measure the benefit of learned representations. Frozen paired evaluations distinguish retained rescues from avoided harms, with full cost reported alongside utility.

Generate this four-condition subset in a new run root; frozen matrices and completed experiments are preserved:

```bash
python run.py configs --root runs/relations --suite ablation --conditions pooled global fixed evocond --run
```

The statistical suite compares full EvoCond, `simple` (raw geometry and untrained identity with the same conditional bandit), and `bernstein` (only the confidence rule changes). `simple` is a combined reference, not a single-module ablation. Sensitivity sweeps use validation only; test results do not select thresholds, confidence rules, or checkpoints.

### Epoch Tails and Checkpoints

Before a suite starts, the runner checks every selected job against its frozen configuration, including normalized paths, sampling settings, training budget, derived schedule, runtime configurations, and the explicit recovery checkpoint. A missing runtime configuration or an existing checkpoint without a recovery selection stops the suite before the first worker starts. Checkpoint preflight checks the FSDP world size against the GPU allocation, every rank's nonempty model, optimizer and scheduler/RNG shard, and the paired state files. The runtime's experiment identity, configuration hash, and recorded step must match that actor checkpoint. Parsed graph and cache checks precede native deserialization.

Configuration and launch-lock files are published only after a complete write. If matrix generation is interrupted, repeat the same command: complete matching files are retained and missing files are generated. A failed native batch concatenation restores the original batch references for a clean retry.

No base question is dropped or duplicated to fill a batch. The last collection batch retains its actual size. A short final actor-memory window publishes all its events and updates the actor once. At the next epoch, the two-batch schedule restarts. The frozen schedule records `questions_per_epoch`, `window_questions`, `tail_questions`, and `total_actor_updates`.

For 10,000 training questions and batch 384, the schedule contains 27 collection batches, with 16 questions in the final batch. Native SEARL performs 27 actor update calls; `pace` and EvoCond perform 14. The final single-batch update covers 16 questions. These counts describe calls into the native actor updater; optimizer minibatch steps remain part of the native training log.

Save and validate at declared actor barriers and the final short window. Recovery restores the paired actor, optimizer, data iterator, graph, registry, and teacher state. An interrupted incomplete window resumes from the preceding paired checkpoint, replaying that window under the same frozen inputs. Preparation is idempotent only for identical artifacts. A changed source or protocol uses a new run directory.

Recovery starts from a fresh runtime or a released actor-memory barrier. It checks the complete actor, registry, representation, and teacher binding before replacing the live inventory. Rejected recovery requests preserve live episodes, pending memory, and the current inventory. An explicit checkpoint map must be nonempty and cover every selected job; restore arguments apply to training and evaluation. Artifact paths use forward slashes relative to their declared root, including when a manifest moves between Windows and Linux.

Native batch assembly validates sequence lengths, response masks, metadata, and window readiness before padding or appending to the pending window. A rejected batch leaves the pending window available for correction and retry.

### Test Evaluation

Use one greedy answer per scheduled base question, `do_sample=false`, temperature 0, top-p 1, and identical execution limits across conditions. Select checkpoints using validation before test evaluation. A checkpoint map explicitly names every condition/seed checkpoint; test access requires `--allow-test`.

Evaluate each benchmark separately. Shared memory is frozen on test, while newly created tools remain private to their current task. The v2 judge uses the declared reference set as the denominator: missing or failed predictions become empty answers and score zero; duplicate predictions and identity mismatches raise errors. Corrupt judge responses do not become model failures. The same Qwen3-32B snapshot, parser, and judge generation settings score all conditions. Four-seed aggregation matches the dataset content hash, input format, question mapping, answer mapping, and reference count. Moving identical input files keeps their identity; changing their interpreted fields creates a different evaluation.

The default experiment uses **four training seeds: 42, 52, 3047, 3407**. For each condition and benchmark, calculate test accuracy separately for every selected seed checkpoint, then report `(score42 + score52 + score3047 + score3407) / 4` and the sample standard deviation with denominator three. Each seed has equal weight; predictions are not pooled or ensembled before metric calculation. Four training seeds produce four accuracy values per condition and benchmark. Report their mean and sample standard deviation; repeated training rollouts are not extra test questions. Report per-benchmark values first, then explicitly distinguish benchmark macro-average from question-weighted average. `summary.py` requires the complete benchmark-by-seed grid, matching test fingerprints and denominators, and the same judge settings. Question-paired intervals remain separate from between-seed variation.

The judge rechecks manifest, reference, prediction, alignment, and scoring-code hashes after loading Qwen3-32B and before publishing the final report. A changed input stops scoring without a completed `judge_report.json`; partial records remain available for inspection. Retry with the frozen inputs and a new output directory. Dataset, prediction, and alignment paths use forward slashes relative to the manifest directory, including `../` when needed. Parser calls receive independent row copies so scoring one condition cannot modify another condition's references.

[benchmark.py](benchmark.py) also defines native evaluation interfaces for [ToolHop](https://huggingface.co/datasets/bytedance-research/ToolHop), [ToolSandbox](https://github.com/apple-aiml-research/ToolSandbox), and [BigCodeBench](https://github.com/bigcode-project/bigcodebench). Implement `NativeEvaluator.run` with public task inputs and `NativeEvaluator.grade` with the benchmark's private reference and official scoring rules. The interface checks the complete case collection and protocol hash before execution, supplies independent copies to adapters, and retains validated receipts against the scheduled denominator. Binary correctness and ToolSandbox's continuous milestone similarity keep their native scales. Plan output publishes `report.json` after the protocol and complete public requests; an interrupted export uses a fresh output directory.

Judge identity includes the scoring source and wrapper hashes as well as the model, parser, metric, and generation settings. The summary hashes the manifest bytes it actually parses. Reports are published as complete files, and an existing output is preserved.

The [ARPO protocol](https://arxiv.org/html/2507.19849v1) motivates declaring cold-start and sampling budgets explicitly; [AgentFlow, Section 4.3](https://arxiv.org/html/2510.05592#S4.SS3) separates training-strategy changes from fixed execution modules. EvoCond's comparison applies the same separation to actor cadence, condition representation, and adoption decisions.

### Memory Fatigue

Structural memory fatigue is a decline in the incremental terminal utility of structural guidance relative to semantic retrieval as training and relation accumulation proceed. Measure both utility and its components: raw task success, full cost, and the clipped cost used by the declared reward. A zero net gain can hide offsetting rescues and harms. A negative net gain can also arise from additional cost without any lost successes. Paired transitions and cost differences identify which observed changes contribute to the average.

The distinction matters during actor learning: successful execution with memory includes both actor capability and memory contribution. Actor progress can raise absolute success while memory's additional contribution declines. EvoCond learns adoption relative to semantic retrieval on the current actor and inventory, while relation feedback retains observational support. Structural guidance can therefore lose influence without deleting a capability needed by another task.

#### Fixed-Prefix Search and Adoption

An actor can learn to reach the same evidence without a previously useful ordering hint. The fixed-prefix search experiment tests this by crossing two checkpoints with semantic order and one supported adjacent swap, holding the relation bank, first search, candidate set, and call budget fixed. The swap is shown at the first decision. The next decision receives the semantic order again. Use the old semantic repeat to verify the replay before comparing checkpoints.

For each question covered by the corpus, let $T$ be the first call at which the actor sees all annotated supporting facts. Set $T=B+1$ when the actor never sees them within budget $B$. Then $T_{\mathrm{semantic}}-T_{\mathrm{swap}}$ equals the sum of the paired evidence-completion differences across budgets $1$ through $B$. The report splits this gain into rescues, displacements, accelerations, and delays. Among questions helped by the swap at the old checkpoint, it also counts where both new branches complete and the new semantic branch reaches evidence at least as early as the old guided branch while the swap adds no timing gain. Answer EM/F1 and actual search counts are reported separately.

Use [fatigue.py](fatigue.py) to prepare separate calibration and evaluation manifests. Run both new-checkpoint branches on calibration questions and all four branches plus `old_repeat` on evaluation questions. Generate passage aliases offline with `--hotpot` and `--corpus`.

```bash
python fatigue.py --search-panel probes/calibration.json --annotations probes/calibrationfacts.json \
  --corpus assets/wiki.jsonl --new-semantic probes/semantic.jsonl \
  --new-structural probes/structural.jsonl --calibrate-search --output probes/adoption.json
```

Adopt the swap for the declared checkpoint, bank, and budget when the one-sided exact sign test over non-tied calibration questions meets $p\leq 0.05$, the mean capped call gain is positive, and no calibration question loses complete evidence at budget $B$. Use one prespecified budget and independent calibration units. The default is semantic order.

Pass `--search-adoption probes/adoption.json` when scoring the disjoint four-cell panel to report the calibrated policy from its already executed branches. To execute that policy with [experiment.py](experiment.py), supply the evaluation manifest with `--search-probe` and select the policy with `--search-adoption`. The launcher checks the checkpoint, bank, budget, retrieval snapshots, source, and execution environment before applying the decision. The actor receives the selected ordering through the existing search probe. Supporting facts are used by the offline scorer.

#### Training Trace

`phases/phaseN.json` now records `memory_sizes.read_snapshot`, `memory_sizes.pending_publication`, and `memory_value`. Inventory counts refer to distinct capabilities, versions, relations, and retained edge events. `memory_value` compares semantic presentation with a prespecified uniform distribution over distinct nonsemantic actual payload classes at the randomized point. Identical payloads count once. With logging probability `p`, the contrast weight is `(target_probability - semantic_probability) / p`; a fixed reward midpoint centers the estimate. This known-propensity IPS diagnostic requires no fitted reward model. The adoption learner retains its cross-fitted DR objective.

Each completed phase's `teacher_update.adoption_evidence` appears as `adoption_evidence` in the trace. It reports the old teacher and candidate's separate DR means against semantic presentation, their difference, the complete hold-out count, and the actor-bank binding. This identifies how the learned proposal changes current adoption value alongside the uniform-list memory diagnostic. Historical phases without that receipt retain an unavailable value.

Every preselected question stays in the denominator. Unreached points, unsupported histories, and a single actual class contribute zero. No collected observations yields an unavailable mean rather than a zero-valued memory effect. Reports include the smallest logging probability, largest contrast weight, sample dispersion, and measured success and costs. Relation-support receipts separately record deduplicated queried edges, conditional mass, query effective support, and signed edge counts; their statistics cover only randomized points with recorded support. Legacy logs without these fields keep support unavailable. Training traces summarize the random-point effect under each logged continuation; the frozen panel below evaluates full presentation policies on the same probe tasks. Completed phases are included; an unfinished tail is counted separately. Neither output selects a deployment policy.

Zero-contrast observations still carry a checked terminal reward and cost receipt. In absolute one-point policy evaluation, their realized reward remains in the full-question average. Each evaluation window uses one frozen snapshot and unique base questions; fitting questions from any branch of a mixed teacher are excluded from its evaluation set.

Live inspection first captures the completed phase reports, then streams a fixed byte prefix of the intervention log. `intervention_sha256` hashes those exact bytes and `intervention_bytes` identifies their length; later appends enter the next inspection. An unfinished final record is counted in `incomplete_tail_bytes`, while missing or extra observations for a completed phase remain errors. The reader releases each phase's raw observations after summarizing it. Output files are published only after the complete report has been written, and existing reports are preserved.

#### Frozen Actor-by-Memory Panel

Freeze two actor snapshots and two relation banks before the probe evaluation. Keep capability identities, tool versions, task set, candidate-generation rule, payload budget, execution protocol, and cost scale common. Relation banks differ in retained relation evidence. In all four cells, run each scheduled base question under `semantic` and `structural` presentation. Structural presentation uses the same fixed rule in every cell; trained teachers do not enter the attribution target.

| Cell | Actor | Relation evidence | Target |
|---|---|---|---|
| `actor0_bank0` | Earlier checkpoint | Earlier bank | Earlier structural lift |
| `actor0_bank1` | Earlier checkpoint | Later bank | Bank effect at fixed actor |
| `actor1_bank0` | Later checkpoint | Earlier bank | Actor effect at fixed bank |
| `actor1_bank1` | Later checkpoint | Later bank | Later structural lift |

Let $B_{ij}$ be structural-minus-semantic net utility. Compute these paired task contrasts before averaging:

| Effect | Contrast |
|---|---|
| Actor | $B_{10}-B_{00}$ |
| Relation bank | $B_{01}-B_{00}$ |
| Interaction | $B_{11}-B_{10}-B_{01}+B_{00}$ |
| Total change | $B_{11}-B_{00}$ |

The first three effects sum to the total change. Further condition-erasure and budget controls locate the mechanism behind each effect. Repeat on seeds 42, 52, 3047, 3407 and use `--panels` for the mean and sample standard deviation over training runs.

The four-seed output retains absolute success, cost, clipped cost, and utility for every presentation arm. Each cell's `paired_success.structural_vs_semantic` contains the following observed transitions:

| Semantic result | Structural result | Count |
|---|---|---|
| Failure | Failure | `both_failed` |
| Failure | Success | `rescued` |
| Success | Failure | `harmed` |
| Success | Success | `both_succeeded` |

`rescue_share` and `harm_share` divide their counts by all scheduled questions; their difference is the success-rate lift. `rescue_rate` divides by semantic failures, while `harm_rate` divides by semantic successes. A stronger semantic execution reduces the available errors and expands the initially successful group. Even unchanged conditional rescue and harm rates can therefore produce a reversal in net success lift. Compare these counts and rates across the frozen actor-by-bank cells before attributing a smaller gain to memory quality.

The panel adds `opportunity_changes` for `actor_at_old_bank`, `actor_at_new_bank`, and `total_change`. Each comparison splits the observed utility change into `opportunity_mix`, `rescue_rate`, `harm_rate`, and `cost`; these sum to `total`. The opportunity term changes the proportions of semantic failures and successes, while the two response terms change guidance outcomes within those groups. Symmetric midpoint weights make every term reverse sign when the comparison is reversed. The cost contribution is the negative change in the clipped cost penalty.

`receiver_transfer` contains the retrospective preference diagnostics described above. These measured-panel choices stay separate from the teacher's randomized training observations. The cold-start fallback logs `Structural memory is in a cold-start blind zone; fully reverting to native semantic reasoning.` and presents the semantic payload while retaining capabilities and relation events.

This accounting locates a decline that comes from fewer rescue opportunities, changed guidance responses, or greater cost. It describes observed groups, whose membership can change with the actor. An empty opportunity group leaves the three opportunity/response terms undefined; observed total and cost changes remain available. Four-seed summaries retain `per_seed` values and `defined_seeds`, and publish a complete mean only when all four seeds define the term. The teacher continues to learn current relative utility from randomized presentation.

Each cell's `benefit_components` accounts for the same full task set: `net_utility_lift = rescue_share - harm_share - cost_penalty`. The signed `cost_penalty` is the frozen reward coefficient times the alternative-minus-reference clipped cost; cost savings make it negative. Full costs remain in the outcome summaries. Optional adopted outcomes receive the same accounting against both semantic and structural execution. Four-seed summaries retain each component's per-seed mean and between-run variation. This separates fewer rescue opportunities, more guidance damage, and greater cost without changing the adoption target.

If an opportunity group is empty, its conditional rate is `null`. Four-seed summaries keep the full `per_seed` counts and `defined_seeds`; a conditional metric missing in any seed has no four-seed mean or standard deviation. Unconditional success lift and net utility retain all four seeds. Optional adopted outcomes add both `adopted_vs_semantic` and `adopted_vs_structural` transition reports.

Paired transitions require both observed outcomes for the same task under the declared decoding and execution protocol. The single-branch randomized training trace estimates marginal contrasts and does not reconstruct a joint transition table. These conditional rates explain the evaluation; the adoption learner continues to optimize net utility over the complete question denominator.

Populate `configs/fatigue.example.json` with actual checkpoint, bank, common-protocol, and cell-file SHA256 values. Set integer `questions` to the full scheduled probe count and `base_ids_sha256` to `control.dynamic.digest(sorted(scheduled_base_ids))`, derived from the frozen probe reference. Paths are relative to the manifest. Each cell file is a JSON object with these fields:

```json
{
  "format": "evocond_fatigue_cell_v1",
  "actor": "<ACTOR_SHA256>",
  "bank": "<RELATION_BANK_SHA256>",
  "seed": 42,
  "protocol_sha256": "<CANONICAL_PROTOCOL_SHA256>",
  "records": []
}
```

`protocol_sha256` is `control.dynamic.digest(manifest["protocol"])`. Export one record per scheduled task with `base_id`, `semantic`, and `structural`. Each outcome has a Boolean `success` and measured `costs` with numeric `actor`, `tools`, and `retrieval` entries. Failed, timed-out, or missing answers remain explicit failed outcomes with their incurred costs. All four files must cover the predeclared reference, including failures; matching subsets cannot reduce the denominator. The importer rejects missing cells, unmatched tasks, repeated checkpoints, corrupt checksums, and nonfinite costs. UTF-8 files with or without a byte-order mark are accepted, while checksums identify the original file bytes.

To measure adoption recovery, add `adopted` outcomes for every task in every cell and a `teacher_sha256` identifying that cell's frozen, current-basis teacher. The report gives adopted-minus-semantic and adopted-minus-structural utility independently of the fixed-structure decomposition. Record call changes alongside payload changes when testing whether recovered utility comes from actual execution decisions.

The comparison targets the learning trajectory of the same actor family. [REM](https://arxiv.org/abs/2610.27377v1) studies in-loop recall and recipient capability; [Anti-Persistence](https://arxiv.org/abs/2610.27406v1) reconstructs temporary guidance from retained trajectories; [the continual-learning study](https://arxiv.org/abs/2610.25858v1) exposes interference under drifting workflows. [CMP](https://arxiv.org/abs/2610.02070v3) identifies query-level utility through randomized retrieval exposure, and [MemCoRL](https://aclanthology.org/2026.acl-long.1804.pdf) alternates retrieval and utilization training. EvoCond studies conditional tool relations whose adoption value changes as the same actor learns, using the crossed panel to distinguish opportunity changes, observed harms, and cost.

## Acknowledgments

The dynamic tool environment and distributed training runtime build on [SEARL](https://github.com/circles-post/SEARL) and [verl](https://github.com/volcengine/verl). Third-party source retains its original copyright notices and licenses.


<details>
<summary>Apache 2.0 license for the adapted SEARL and verl sources</summary>

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>
