"""load_tokenizer_json() on a tokenizer.json's added tokens, held to a reference that cuts them as Hugging Face's added
vocabulary does, by explicit passes over the text: every added token, special or not, cut out before the pre-tokenizer
reads the text, those without normalized out of the whole text and those with it out of each stretch left, the earliest
first and the longest of those that begin at one place; the tokens that are not special whatever a call allows, the
special ones where it allows them. Seeded small models are written as tokenizer.json files by the tests and read
through every call that encodes, a stream pushed in two parts at every place among them; the stretches between the
tokens are held to the encoding of the same file without its added tokens."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import pathlib
import random

import pytest

import matisse_tokenizer

LETTERS = "ab"
"""The letters the models merge."""

PIECES = ["a", "b", "<", ">", " ", "é", "!"]
"""The characters added tokens are spelled with and texts drawn from: letters, marks, the space and a code point of two
bytes, so that the spellings overlap, begin one another and end inside one another."""

MODELS = 48
"""The seeded models written."""

TEXTS = 40
"""The seeded texts each model is held to the reference on."""


@dataclasses.dataclass(frozen=True)
class Added:
    """An added token as a tokenizer.json lists it."""

    content: str
    """The text it stands for."""

    id: int
    """Its id."""

    special: bool
    """Whether it is special, cut out only where a call allows it."""

    normalized: bool
    """Whether it is cut out of the stretches the others leave."""


@functools.cache
def byte_map() -> dict[int, str]:
    """Returns GPT-2's byte-to-character map, under which a ByteLevel tokenizer.json spells its bytes.

    Returns:
        The character of every byte.
    """
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [byte for byte in range(256) if byte not in printable]
    return {byte: chr(byte) for byte in printable} | {byte: chr(0x100 + n) for n, byte in enumerate(others)}


def mapped(text: str) -> str:
    """Returns a text as a ByteLevel vocabulary spells it, each byte the character of GPT-2's byte map.

    Args:
        text: The text.

    Returns:
        The spelling.
    """
    return "".join(byte_map()[byte] for byte in text.encode("utf-8"))


def model_vocabulary(merges: list[tuple[str, str]]) -> dict[str, int]:
    """Returns the vocabulary of a byte-level model: the 256 single bytes at their values, then each merge's product.

    Args:
        merges: The merges, each two parts of text.

    Returns:
        The vocabulary, spelled under the byte map.
    """
    vocab = {byte_map()[byte]: byte for byte in range(256)}
    for left, right in merges:
        vocab.setdefault(mapped(left + right), len(vocab))
    return vocab


def written(directory: pathlib.Path, merges: list[tuple[str, str]], added: list[Added]) -> pathlib.Path:
    """Writes a tokenizer.json of a byte-level BPE model under GPT-2's ByteLevel pre-tokenizer with its added tokens.

    Args:
        directory: The directory.
        merges: The merges, each two parts of text.
        added: The added tokens, in the file's order.

    Returns:
        The file's path.
    """
    document = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": token.id,
                "content": token.content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": token.normalized,
                "special": token.special,
            }
            for token in added
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": model_vocabulary(merges),
            "merges": [[mapped(left), mapped(right)] for left, right in merges],
        },
    }
    path = directory / f"tokenizer-{len(list(directory.iterdir()))}.json"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def generated_model(seed: int) -> tuple[list[tuple[str, str]], list[Added]]:
    """Returns a seeded small model: a few merges over the letters and the space, and two to six added tokens over the
    pieces, each special or not and normalized or not, none spelled as a vocabulary entry, at the ids Hugging Face
    gives them past the vocabulary.

    Args:
        seed: The seed.

    Returns:
        The merges and the added tokens.
    """
    seeded = random.Random(seed)
    parts = list(LETTERS) + [" "]
    merges: list[tuple[str, str]] = []
    for _ in range(seeded.randint(0, 5)):
        pair = (seeded.choice(parts), seeded.choice(parts))
        if pair not in merges and len(pair[0] + pair[1]) <= 4:
            merges.append(pair)
            parts.append(pair[0] + pair[1])
    vocab = model_vocabulary(merges)
    contents: list[str] = []
    for _ in range(seeded.randint(2, 6)):
        content = "".join(seeded.choice(PIECES) for _ in range(seeded.randint(1, 3)))
        if content not in contents and mapped(content) not in vocab:
            contents.append(content)
    added = [
        Added(content, len(vocab) + index, seeded.random() < 0.5, seeded.random() < 0.5)
        for index, content in enumerate(contents)
    ]
    return merges, added


def generated_texts(seed: int, added: list[Added]) -> list[str]:
    """Returns seeded texts for a model: its pieces and its added tokens' contents, joined.

    Args:
        seed: The seed.
        added: The added tokens.

    Returns:
        The texts.
    """
    seeded = random.Random(seed * 7919 + 3)
    shapes = PIECES + [token.content for token in added] * 2 + ["ab", " a", "\n"]
    return ["".join(seeded.choice(shapes) for _ in range(seeded.randint(0, 6))) for _ in range(TEXTS)]


def hugging_face_cut(text: str, tokens: list[Added]) -> list[tuple[int, int, Added]]:
    """Returns where Hugging Face's added vocabulary cuts tokens out of a text, by explicit passes: those without
    normalized out of the whole text, then those with it out of each stretch the first pass leaves, each pass taking at
    every place from the front the longest token that begins there and going on after it.

    Args:
        text: The text.
        tokens: The tokens cut out.

    Returns:
        Each token's start, end and token, in order.
    """

    def one_pass(begin: int, end: int, normalized: bool) -> list[tuple[int, int, Added]]:
        found = []
        at = begin
        while at < end:
            here = [token for token in tokens if token.normalized == normalized and text.startswith(token.content, at)]
            here = [token for token in here if at + len(token.content) <= end]
            if not here:
                at += 1
                continue
            longest = max(here, key=lambda token: len(token.content))
            found.append((at, at + len(longest.content), longest))
            at += len(longest.content)
        return found

    cuts = []
    begin = 0
    for start, end, token in one_pass(0, len(text), False):
        cuts += one_pass(begin, start, True)
        cuts.append((start, end, token))
        begin = end
    cuts += one_pass(begin, len(text), True)
    return cuts


def reference_ids(plain: matisse_tokenizer.Encoding, text: str, tokens: list[Added]) -> list[int]:
    """Returns a text's ids by the reference: the tokens cut out as hugging_face_cut() cuts them, each emitting its id,
    and each stretch between them encoded by an encoding of the same model without added tokens.

    Args:
        plain: The encoding of the model without added tokens.
        text: The text.
        tokens: The tokens cut out.

    Returns:
        The ids.
    """
    ids = []
    begin = 0
    for start, end, token in hugging_face_cut(text, tokens):
        ids += plain.encode_ordinary(text[begin:start])
        ids.append(token.id)
        begin = end
    return ids + plain.encode_ordinary(text[begin:])


def streamed(encoding: matisse_tokenizer.Encoding, parts: list[str]) -> list[int]:
    """Returns the ids a stream returns for a text pushed in parts, after each push and when finished.

    Args:
        encoding: The encoding.
        parts: The parts.

    Returns:
        The ids.
    """
    stream = encoding.stream()
    ids = []
    for part in parts:
        ids += stream.push(part)
    return ids + stream.finish()


def test_added_tokens_are_cut_out_as_hugging_face_s_passes_cut_them_by_every_call_and_every_two_part_stream(tmp_path):
    accepted = not_special = 0

    for seed in range(MODELS):
        merges, added = generated_model(seed)
        path = written(tmp_path, merges, added)
        try:
            ours = matisse_tokenizer.load_tokenizer_json(path)
        except ValueError:
            # Two special tokens one of which begins the other, or a token that is not special overlapping a special
            # one of its pass, both refused.
            continue
        plain = matisse_tokenizer.load_tokenizer_json(written(tmp_path, merges, []))
        accepted += 1
        specials = [token for token in added if token.special]
        others = [token for token in added if not token.special]
        not_special += bool(others)

        assert ours.special_tokens_set == {token.content for token in specials}
        assert ours.max_token_value == max([plain.max_token_value] + [token.id for token in added])

        texts = generated_texts(seed, added)
        for subset in itertools.chain.from_iterable(
            itertools.combinations(specials, size) for size in range(len(specials) + 1)
        ):
            allowed = {token.content for token in subset}
            cut = list(subset) + others
            for text in texts:
                expected = reference_ids(plain, text, cut)
                case = (seed, text, sorted(allowed))
                assert ours.encode(text, allowed_special=allowed, disallowed_special=()) == expected, case
                assert ours.encode_to_numpy(text, allowed_special=allowed, disallowed_special=()).tolist() == expected
                assert ours.encode_parallel(text, 3, allowed_special=allowed, disallowed_special=()) == expected, case
                assert ours.decode(expected) == text, case
            batch = ours.encode_batch(texts, allowed_special=allowed, disallowed_special=())
            assert batch == [reference_ids(plain, text, cut) for text in texts]

        for text in texts:
            expected = reference_ids(plain, text, others)
            assert ours.encode_ordinary(text) == expected, (seed, text)
            for split in range(len(text) + 1):
                assert streamed(ours, [text[:split], text[split:]]) == expected, (seed, text, split)

    assert accepted >= MODELS // 3
    assert not_special >= MODELS // 4


def test_an_added_token_that_is_not_special_decodes_to_its_content_and_is_no_special_token(tmp_path):
    vocab = model_vocabulary([])
    added = [Added("<think>", len(vocab), False, False), Added("<|end|>", len(vocab) + 1, True, False)]
    ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, [], added))
    think = len(vocab)

    assert ours.encode_ordinary("a<think>b") == [ord("a"), think, ord("b")]
    assert ours.encode("a<think>b<|end|>", allowed_special="all") == [ord("a"), think, ord("b"), think + 1]
    assert ours.decode_single_token_bytes(think) == b"<think>"
    assert ours.encode_single_token("<think>") == think
    assert ours.special_tokens_set == {"<|end|>"}
    assert not ours.is_special_token(think)
    assert ours.n_vocab == think + 2
    with pytest.raises(ValueError, match="disallowed special token '<\\|end\\|>'"):
        ours.encode("<think><|end|>")


def test_an_added_token_overlapping_a_special_token_of_its_pass_is_refused_naming_both(tmp_path):
    vocab = model_vocabulary([])
    overlapping = [Added("<t", len(vocab), False, False), Added("t>", len(vocab) + 1, True, False)]
    apart = [Added("<t", len(vocab), False, True), Added("t>", len(vocab) + 1, True, False)]

    with pytest.raises(ValueError, match='the added token "<t", which is not special, and the special token "t>"'):
        matisse_tokenizer.load_tokenizer_json(written(tmp_path, [], overlapping))
    ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, [], apart))
    assert ours.encode("<t>", allowed_special="all") == [ord("<"), len(vocab) + 1]
