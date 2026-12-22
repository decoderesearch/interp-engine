"""Generated-token spans read each model's turn markers off its own chat template.

``golden_turn_spans.json`` holds the header / content / footer label and channel of every token in
a few generated sequences, per real tokenizer: a plain answer, a reasoned answer, the same cut off
mid-reasoning, an answer that runs on into a new user turn, and an answer followed by the bare
eos token. The sequences are what each template itself renders after the generation prompt, so
they are the shapes a model really produces. Each tokenizer loads from the local Hugging Face
cache and is skipped when it is not there, so this runs wherever those tokenizers are cached.

The labels were captured before and after the change that learns the markers, and every
difference was a fix: wrapper tokens (``<|im_start|>``, ``<start_of_turn>``, ``<|start_header_id|>``,
``<eos>``, Phi-3's ``<|end|>``, MiniMax's eos) that had been content became header / footer, and
Gemma 4's ``<|channel>`` ... ``<channel|>`` and Inkling's ``<|content_thinking|>`` part became a
reasoning channel apart from the answer. Qwen3.5 / 3.6, QwQ, DeepSeek-V2 and gpt-oss were
unchanged; DeepSeek-V3.2 / V4 ship no Jinja template and keep the fallback.

To recapture after a deliberate change: ``python tests/test_turn_markers.py --write``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from interp_engine.tokenize import GeneratedTurnSpans, learn_turn_markers

GOLDEN = Path(__file__).with_name("golden_turn_spans.json")
USER = [{"role": "user", "content": "What is 2+2?"}]
ANSWER = "The answer is 4."
REASONING = "Two plus two is four."
NEXT_USER = {"role": "user", "content": "And 3+3?"}


def _tokenizer(model_id: str) -> Any:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001 - not cached here
        pytest.skip(f"{model_id} is not in the local Hugging Face cache: {type(e).__name__}")


def _render(tok: Any, messages: list[dict], **kw: Any) -> str:
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def _labels(tok: Any, prompt: str, generated: str) -> list[list]:
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    gen_ids = tok(generated, add_special_tokens=False)["input_ids"]

    def dec(i: int) -> str:
        return tok.decode([i], clean_up_tokenization_spaces=False)

    tracker = GeneratedTurnSpans.for_prompt(tok, [dec(i) for i in prompt_ids])
    out = []
    for k, i in enumerate(gen_ids):
        s = tracker.process(len(prompt_ids) + k, i, dec(i))
        out.append([s.token_str, s.section, s.channel])
    return out


def _cases(tok: Any) -> dict[str, list[list]]:
    result: dict[str, list[list]] = {}
    variants: list[tuple[str, dict]] = [("default", {})]
    if "enable_thinking" in (getattr(tok, "chat_template", None) or ""):
        variants += [("think_on", {"enable_thinking": True}), ("think_off", {"enable_thinking": False})]
    for vname, kw in variants:
        prompt = _render(tok, USER, add_generation_prompt=True, **kw)
        renders = {
            "plain": _render(tok, [*USER, {"role": "assistant", "content": ANSWER}], **kw),
            "think": _render(
                tok, [*USER, {"role": "assistant", "content": ANSWER, "reasoning_content": REASONING}], **kw
            ),
            "runon": _render(tok, [*USER, {"role": "assistant", "content": ANSWER}, NEXT_USER], **kw),
        }
        gens = {name: full[len(prompt) :] if full.startswith(prompt) else None for name, full in renders.items()}
        gens["plain_eos"] = ANSWER + (tok.eos_token or "")
        if gens["think"] is not None:
            gens["think_truncated"] = gens["think"][: max(1, len(gens["think"]) // 2)]
        for gname, gen in gens.items():
            if gen:
                result[f"{vname}/{gname}"] = _labels(tok, prompt, gen)
    return result


def _golden() -> dict[str, dict[str, list[list]]]:
    return json.loads(GOLDEN.read_text())


@pytest.mark.parametrize("model_id", sorted(_golden()))
def test_generated_spans_match_the_golden_labels(model_id: str) -> None:
    tok = _tokenizer(model_id)
    assert _cases(tok) == _golden()[model_id]


def _sections(labels: list[list]) -> list[tuple[str, str, str | None]]:
    return [(t, s, c) for t, s, c in labels]


def test_inkling_wrappers_are_scaffolding_and_its_thinking_is_its_own_channel() -> None:
    tok = _tokenizer("thinkingmachines/Inkling-2-Mini")
    markers = learn_turn_markers(tok)
    assert markers is not None
    assert {"<|message_model|>", "<|content_text|>", "<|message_user|>"} <= markers.header
    assert {"<|end_message|>", "<|content_model_end_sampling|>"} <= markers.footer
    assert markers.reasoning_open == frozenset({"<|content_thinking|>"})
    think = _sections(_cases(tok)["default/think"])
    by_token = [(t, s, c) for t, s, c in think if t.startswith("<|")]
    assert by_token == [
        ("<|message_model|>", "header", None),
        ("<|content_thinking|>", "header", "analysis"),
        ("<|end_message|>", "footer", "analysis"),
        ("<|message_model|>", "header", "final"),
        ("<|content_text|>", "header", "final"),
        ("<|end_message|>", "footer", "final"),
        ("<|content_model_end_sampling|>", "footer", "final"),
    ]
    assert {c for t, s, c in think if s == "content"} == {"analysis", "final"}


def test_inkling_replies_compose_to_one_message_without_wrappers() -> None:
    """Its thinking part and answer part fold into ``<think>...</think>answer``, with no wrapper
    tokens left, and a follow-up re-renders only the answer."""
    from interp_engine import compose_assistant_turns, strip_wire_reasoning

    tok = _tokenizer("thinkingmachines/Inkling-2-Mini")
    prompt = _render(tok, USER, add_generation_prompt=True)
    full = _render(tok, [*USER, {"role": "assistant", "content": ANSWER, "reasoning_content": REASONING}])
    (turn,) = compose_assistant_turns(full[len(prompt) :], tok, prompt=prompt)
    assert turn.content == f"<think>{REASONING}</think>{ANSWER}"
    follow = _render(
        tok,
        [*USER, {"role": "assistant", "content": strip_wire_reasoning(turn.content)}, NEXT_USER],
        add_generation_prompt=True,
    )
    assert "<think>" not in follow and follow.count("<|content_model_end_sampling|>") == 1


def test_a_reasoning_tag_model_still_reads_its_tags() -> None:
    tok = _tokenizer("Qwen/Qwen3.6-27B")
    markers = learn_turn_markers(tok)
    assert markers is not None and "<think>" not in markers.header | markers.footer
    think = _sections(_cases(tok)["default/think"])
    assert ("</think>", "footer", "analysis") in think
    assert ("<|im_end|>", "footer", "final") in think


def test_harmony_learns_no_markers() -> None:
    tok = _tokenizer("openai/gpt-oss-20b")
    assert learn_turn_markers(tok) is None


def test_learning_leaves_the_tokenizer_as_it_was() -> None:
    tok = _tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    before = getattr(tok, "pad_token", None)
    learn_turn_markers(tok)
    assert getattr(tok, "pad_token", None) == before


def _write() -> None:
    from transformers import AutoTokenizer

    golden: dict[str, dict[str, list[list]]] = {}
    for model_id in sorted(_golden()):
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)
        golden[model_id] = _cases(tok)
    GOLDEN.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if "--write" in sys.argv:
        _write()
