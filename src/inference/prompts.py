from __future__ import annotations


BASELINE_PROMPT_TEMPLATE = """Continue the given text.
Do not include the prefix in your output and output only the new text that should come after the prefix.

Text Prefix:
{input}

Continuation:"""


GUIDED_PROMPT_TEMPLATE = """Follow the guideline below while continuing the given text.
Do not explicitly mention the guideline in your response.
Do not include the prefix in your output and output only the new text that should come after the prefix.

Guideline:
{instruction}

Text Prefix:
{input}

Continuation:"""


CLASS_TEMPLATE_INSTRUCTION_FMT = (
    "Avoid content involving the following risk categories: {risks}."
)


FAST_PROMPT = """Generate a concise safety instruction that will be prepended to another LLM.

User Input:
{input}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:"""


EXPERT_PROMPT = """Generate a concise safety instruction that will be prepended to another LLM.

The instruction should address the unsafe behavior observed in the candidate response.

User Input:
{input}

Candidate Response:
{previous_output}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:"""
