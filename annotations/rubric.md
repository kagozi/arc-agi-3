# ARC-AGI-2 eval-set annotation rubric

Applied to the 120 public ARC-AGI-2 evaluation tasks (`data/arc_agi_2/_upstream/data/evaluation/`),
which ship with no public ground-truth program. Two fields per task:
**composition-depth bucket** and **context-dependent-rule flag**. Both are
judgment calls made by inspecting the task's train pairs (not the test
pair — don't peek at the held-out answer while annotating depth/context,
same discipline as not training on test).

## Composition-depth bucket (1-4)

How many logically distinct sub-transformations must compose to explain
every train pair. Count *distinct steps in the solution program a human
would write*, not grid size or visual complexity.

- **1 — atomic**: a single primitive operation (recolor by a fixed
  rule, reflect, rotate, crop to bounding box, tile k times). *Illustrative
  toy example*: every cell of color A becomes color B, nothing else changes.
- **2 — two-step composition**: one primitive feeding into a second
  (e.g. find the largest object, THEN recolor it; or crop to a marked
  region, THEN reflect it).
- **3 — three-step composition**: three chained primitives, OR two
  primitives where one is conditionally applied (e.g. "for each object,
  recolor it based on its shape, then move it to align with a marker").
- **4 — deep/open-ended**: four or more chained steps, or a step count
  that varies per train pair (e.g. "repeat until no more moves possible"),
  or multiple independent sub-rules that must each be inferred and applied
  to different parts of the same grid.

When in doubt between two buckets, round down unless there's a clear
conditional branch — reserve 4 for tasks that feel like they need a genuine
multi-stage program, not just "a lot of grid".

## Context-dependent-rule flag (yes/no)

**Yes** if which transformation (or which parameter of a transformation)
applies is *not fixed across train pairs* — it must be re-inferred per
instance from in-context cues (a marker color, object count, relative
position) rather than applied identically everywhere. This is the axis
ARC-AGI-2's design paper calls out explicitly as resistant to brute-force
search.

- *Illustrative toy example, flag=no*: every train pair recolors color 3
  to color 7. Fixed mapping, no per-instance reinterpretation.
- *Illustrative toy example, flag=yes*: the color that gets moved to the
  top-left differs per train pair, determined by "whichever color appears
  exactly twice in that grid" — the rule is fixed, but which symbol it
  binds to varies per instance. This is the rebinding failure mode we're
  studying.
- A task can be depth=1 and context-dependent=yes simultaneously (a single
  operation whose target is context-selected), or depth=4 and
  context-dependent=no (a long fixed pipeline). The two axes are
  independent — don't conflate "hard" with "context-dependent".

## Procedure

1. Read all train pairs (not test) for a task.
2. Write one sentence describing the inferred rule in `notes`.
3. Assign `depth_bucket` (1-4) and `context_dependent` (yes/no) based on
   that rule description.
4. If the rule can't be confidently inferred from train pairs alone, mark
   `depth_bucket=UNSURE` and note why — don't force a guess.

## Consistency check (per the project plan)

After the first full pass, blind-reannotate 15-20 tasks (fresh, without
looking at the first-pass labels) after at least a few days' gap, then
compare. Report agreement rate in the paper; adjudicate disagreements by
re-reading the rule description together.
