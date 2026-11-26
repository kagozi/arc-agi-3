"""Builds zero/few-shot prompts for ARC tasks from the harness's grid serializer."""
from .serialize import Grid, grid_to_text

SYSTEM_PROMPT = (
    "You are solving an ARC-AGI puzzle. You will see pairs of input/output "
    "grids that demonstrate a transformation rule, then a new input grid. "
    "Each grid is a list of rows; each cell is an integer color 0-9. Infer "
    "the rule from the training pairs and apply it to the test input. "
    "Respond with ONLY the output grid as a JSON list of lists of ints, "
    "nothing else."
)


def build_task_prompt(train_pairs: list[dict], test_input: Grid) -> str:
    """train_pairs: list of {"input": Grid, "output": Grid} dicts (ARC task JSON format)."""
    parts = []
    for i, pair in enumerate(train_pairs, 1):
        parts.append(
            f"Example {i}:\nInput: {grid_to_text(pair['input'])}\n"
            f"Output: {grid_to_text(pair['output'])}"
        )
    parts.append(f"Test:\nInput: {grid_to_text(test_input)}\nOutput:")
    return "\n\n".join(parts)
