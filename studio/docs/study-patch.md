# Test a paired activation patch

Test whether replacing one feature group reverses the target and foil winners in both directions while a matched control preserves them.

```sh
owh study sample patch > patch.json
owh study run patch.json patch-run
```

Keep the printed receipt digest separately. With that digest in `RECEIPT`, run `owh study check patch-run --expected "$RECEIPT"` to replay.

The sample uses four synthetic pairs. On discovery case `d1`, the target minus foil logit margin is −0.5 on the corrupt input. Restoring A or B leaves it at −0.5. Restoring both raises it to 1.5. The default selects AB, which passes both transfer pairs. The strongest discovery singleton passes neither. The example spends one turn and 72 suffix evaluations, or 1,008 dense multiply-adds.

## Supply your own pairs

Replace `inputs` in the sample before planning. Use one activation boundary, a frozen suffix and aligned donors throughout.

- Each of 2–64 `cases` has a unique `id`, a `template`, a `split` of `discovery` or `transfer`, equal-width `clean` and `corrupt` activation vectors, and distinct zero-based `target` and `foil` class indices. Use short ASCII identifiers. Both splits need cases. Keep entire template families together.
- Use each pair of activation vectors once across the whole study. Reversing the vectors or changing labels, IDs or templates still counts as repetition. The check compares exact numeric values. Pairs can share one endpoint, and a single pair with identical endpoints stays in the denominator. Check near-duplicates and semantic independence separately.
- `sites.A` and `sites.B` are nonempty lists of disjoint feature indices. Preselect unrelated indices at the same position in `sites.control`. The first `len(A)` match A, the remaining `len(B)` match B, and all match AB. All three lists are mutually disjoint. Width matching leaves activation scale and semantic relevance to the experimenter.
- `suffix.kind` is `linear` for a single `output` layer or `relu` for a `hidden` layer followed by ReLU and `output`. Each layer computes `weight @ x + bias`, one weight row per output. Supply 4–512 input features, 1–128 hidden units if used, and 2–64 output classes. All numbers must be finite with magnitude at most 1,000,000.

The [working PyTorch example](activation-pairs.md) captures and verifies a classifier suffix. For real representations, [capture aligned states with `torch_sites.trace`](torch-sites.md) in evaluation mode. Use `trace_result.states[alias][row, position].tolist()` at the same valid physical position for each pair. Check the full suffix against original logits before interpreting an effect. If the input is a projection or the supplied readout is a proxy, the result applies only to that readout. For a larger decoder, repeat the intervention in the actual model using the trace adapter. Treat activation files, case IDs and reports as potentially sensitive.

## Read the evidence

Each pair starts with clean C and corrupt K. Two identity patches use each recipient as its own donor. The study then replaces A, B, AB and their matched controls separately in both directions, always starting from a fresh recipient. It rechecks both endpoints. These 18 evaluations include the rechecks even when the logits match exactly.

With `m = target logit − foil logit`, the recorded effects are

- `R = m(K with clean features) − m(K)` for restoration
- `D = m(C) − m(C with corrupt features)` for damage
- `I = m(AB) − m(A) − m(B) + m(base)` on each background under `factorial.restore.interaction` and `factorial.noise.interaction`

The sign of I uses the patched margins in both directions. Linear readouts give the same R and D and zero I up to rounding. Count the two directions as paired measurements. With `max(a,b) − 0.5` and endpoints (0,0) and (1,1), either feature restores the target, neither alone is required, and I is −1. Conversely, margins of −3, −1, −1 and 1 give a joint-only hit with zero I.

Each `rows` entry records logits, target probability across all supplied classes, the gap to the strongest other class, the unique winner or null, and exact top ties. A strict target hit requires a positive gap. The target can beat the foil and still lose to a third class.

## Make one choice

The actor sees discovery diagnostics and controls. It returns one of `{"op":"nominate","site":"A"}`, the same action with B or AB, or `{"op":"abstain"}`. The default takes the narrowest group passing every discovery pair, resolving ties in A, B, AB order. It abstains if none qualify. Abstention leaves transfer unscored. A nomination runs the complete fixed transfer panel once. Keep the original spec away from a blinded actor.

A pair passes only when all of the following hold.

1. The target wins clean and the foil wins corrupt. Restoration makes the target win and noising makes the foil win. Each win is strict.
2. The matched control changes every selected value and retains both initial winners. R and D each exceed zero and their respective control effects.
3. Target probability is higher on clean than corrupt, rises with restoration and falls with noising.

Support requires every discovery and transfer pair to pass. The nomination is refuted if every transfer pair has the expected clean and corrupt contrast, including probability ordering, and both nominated margin effects are nonpositive throughout. Other scored outcomes are inconclusive. Weak, reversed and tied cases remain visible.

`strongest_single` ranks A and B by discovery pass count, then narrower width, then A first. `against_single` counts paired transfer passes gained and lost against that choice. The leave-one-template-out pass-rate range shows sensitivity to template composition when two or more templates are present. It supplies no population confidence guarantee.

This local check measures an intervention on the supplied suffix. It cannot establish circuit completeness, identify a unique path, justify a weight repair or establish an agent advantage. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) study sensitivity to corruption method and metric. [Heimersheim and Nanda](https://arxiv.org/abs/2404.15255) explain the limits of inferring necessity and sufficiency from patching. [Wang et al.](https://arxiv.org/abs/2211.00593) investigate indirect object identification in GPT-2 small with a broader circuit analysis. This recipe does not implement their path patching.
