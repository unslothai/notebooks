# Unsloth Notebooks - Notebooks for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GRPOTrainer cuts the templated prompt to max_prompt_length from the left, so the
length cell must count the chat template's tokens as well."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import notebook_inventory as ni  # noqa: E402


class _Tokenizer:
    def __call__(self, text):
        return {"input_ids": text.split()}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "<system> <user> " + messages[0]["content"] + " <assistant>" * add_generation_prompt
        return text.split() if tokenize else text


def _length_expressions():
    for path in ni.iter_notebooks():
        for _, source in ni.iter_code_cells(path):
            if "maximum_length = len(" not in source or "prompt.strip()" not in source:
                continue
            for node in ast.walk(ast.parse(ni.strip_jupyter_magics(source))):
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "maximum_length":
                    yield path, ast.unparse(node.value)


_CASES = list(_length_expressions())


def test_length_cells_found():
    assert _CASES, "no notebook measures its GRPO prompt"


@pytest.mark.parametrize("path,expression", _CASES, ids=[f"{p.parent.name}/{p.name}" for p, _ in _CASES])
def test_prompt_length_counts_the_chat_template(path, expression):
    length = eval(expression, {"tokenizer": _Tokenizer(), "prompt": "a short prompt"})
    assert length == 6, f"{path.name}: max_prompt_length would cut the templated prompt"
