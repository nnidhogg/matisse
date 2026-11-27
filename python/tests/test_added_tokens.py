"""load_tokenizer_json() on a tokenizer.json's added tokens, held to a reference that cuts them as Hugging Face's added
vocabulary does, by explicit passes over the text: every added token, special or not, cut out before the pre-tokenizer
reads the text, those without normalized out of the whole text and those with it out of each stretch left, the earliest
first and the longest of those that begin at one place; the tokens that are not special whatever a call allows, the
special ones where it allows them; and the vocabulary read whole, an added token's entry the ordinary token at its id
and one outside the byte map or whose key is empty a hole. Seeded small models are written as tokenizer.json files by
the tests and read through every call that encodes, a stream pushed in two parts at every place among them; the
stretches between the tokens are held to the encoding of the same file without its added tokens. A file under Tekken's
pattern, which no rank file is published under, reads as tekken, one under Qwen2's as qwen2, as do those under StableLM
2's and Ling's spellings of it, one under StarCoder's Digits and ByteLevel as starcoder, and those under DeepSeek-V3's
Splits and DeepSeek Coder's Splits and Digits as deepseek_v3 and deepseek_coder, a byte a vocabulary lacks is dropped
from its piece by every call, as Hugging Face's model drops it, and under an NFC normalizer each stretch the unmarked
tokens leave is normalized alone."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import pathlib
import random

import pytest

import matisse_tokenizer
from matisse_tokenizer.registry import QWEN2_PATTERN, TEKKEN_PATTERN

LETTERS = "ab"
"""The letters the models merge."""

STABLELM2_PATTERN = QWEN2_PATTERN.replace(r"\r", "\r").replace(r"\n", "\n")
"""Qwen2's pattern as the tokenizer.json of stabilityai/stablelm-2-1_6b spells it, a raw carriage return and line feed
for each escape."""

LING_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)
"""Qwen2's pattern as the tokenizer.json of inclusionAI/Ling-lite spells it."""

DIGITS_THEN_BYTE_LEVEL = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Digits", "individual_digits": True},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
    ],
}
"""StarCoder's pre-tokenizer as the tokenizer.json of bigcode/starcoder2-3b writes it, a Digits of single digits
followed by a ByteLevel with its regex."""

BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
"""A ByteLevel without its regex, as DeepSeek's files write it after their Splits."""

DEEPSEEK_V3_SPLITS = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False}
        for regex in [
            r"""\p{N}{1,3}""",
            "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
            r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"""
            "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        ]
    ]
    + [BYTE_LEVEL],
}
"""DeepSeek-V3's pre-tokenizer as the tokenizer.json of deepseek-ai/DeepSeek-V3 writes it, three Splits followed by a
ByteLevel without its regex."""

DEEPSEEK_CODER_SPLITS = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False}
        for regex in ["[\r\n]", r"""\s?\p{L}+""", r"""\s?\p{P}+""", "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+"]
    ]
    + [{"type": "Digits", "individual_digits": True}, BYTE_LEVEL],
}
"""DeepSeek Coder's pre-tokenizer as the tokenizer.json of deepseek-ai/deepseek-coder-1.3b-base writes it, four Splits
and a Digits of single digits followed by a ByteLevel without its regex."""

PIECES = ["a", "b", "<", ">", " ", "é", "!", "\t", "\u3000"]
"""The characters added tokens are spelled with and texts drawn from: letters, marks, a code point of two bytes and
white space of one and three bytes, so that the spellings overlap, begin one another and end inside one another, and
runs of white space stand beside them."""

WHITE_SPACE = frozenset(chr(point) for point in [*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B)])
WHITE_SPACE |= frozenset(chr(point) for point in [0x2028, 0x2029, 0x202F, 0x205F, 0x3000])
"""Unicode's White_Space, which the regex crate's \\s reads and Hugging Face's lstrip and rstrip take."""

MODELS = 96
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

    lstrip: bool = False
    """Whether it takes the white space before it."""

    rstrip: bool = False
    """Whether it takes the white space after it."""


@dataclasses.dataclass(frozen=True)
class Model:
    """A small byte-level model as the tests write it."""

    merges: list[tuple[str, str]]
    """The merges, each two parts of text, their products the vocabulary's entries after the 256 bytes."""

    added: list[Added]
    """The added tokens, in the file's order."""

    ignore_merges: bool
    """Whether a piece that is a token is looked up whole."""

    raw: list[str]
    """The added tokens' contents given an entry of their own spelled as the content, outside the byte map, after the
    merges' products."""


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


def written(directory: pathlib.Path, model: Model, with_added: bool = True) -> pathlib.Path:
    """Writes a tokenizer.json of a byte-level BPE model under GPT-2's ByteLevel pre-tokenizer, with its added tokens
    and their entries outside the byte map or without either.

    Args:
        directory: The directory.
        model: The model.
        with_added: Whether the added tokens and their entries outside the byte map are written.

    Returns:
        The file's path.
    """
    added = model.added if with_added else []
    vocab = model_vocabulary(model.merges)
    for content in model.raw if with_added else []:
        vocab[content] = len(vocab)
    document = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": token.id,
                "content": token.content,
                "single_word": False,
                "lstrip": token.lstrip,
                "rstrip": token.rstrip,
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
            "ignore_merges": model.ignore_merges,
            "vocab": vocab,
            "merges": [[mapped(left), mapped(right)] for left, right in model.merges],
        },
    }
    path = directory / f"tokenizer-{len(list(directory.iterdir()))}.json"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def generated_model(seed: int) -> Model:
    """Returns a seeded small model: a few merges over the letters and the space, the whole-piece lookup on or off, and
    two to six added tokens over the pieces, each special or not and normalized or not, at the ids Hugging Face gives
    them: a content that is a vocabulary entry, as a letter or a merge's product is, at the entry's id, a content with
    a space at an entry of its own outside the byte map, a hole, or past the vocabulary.

    Args:
        seed: The seed.

    Returns:
        The model.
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
        content = "".join(seeded.choice(PIECES + parts[len(LETTERS) + 1 :]) for _ in range(seeded.randint(1, 3)))
        if content not in contents:
            contents.append(content)
    raw = [content for content in contents if " " in content and content not in vocab and seeded.random() < 0.5]
    for content in raw:
        vocab[content] = len(vocab)
    added = []
    after = len(vocab)
    for content in contents:
        given = vocab.get(content)
        if given is None:
            given = after
            after += 1
        flags = [seeded.random() < 0.5 for _ in range(2)] + [seeded.random() < 0.25 for _ in range(2)]
        added.append(Added(content, given, *flags))
    return Model(merges, added, seeded.random() < 0.5, raw)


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
    every place from the front the longest token that begins there, with the white space before it back to the end of
    the one before where it is marked lstrip and the white space after it to the stretch's end where it is marked
    rstrip, and going on after the token's spelling, as tokenizer/added_vocabulary.rs's find_matches() does.

    Args:
        text: The text.
        tokens: The tokens cut out.

    Returns:
        Each token's start, end and token, in order.
    """

    def one_pass(begin: int, end: int, normalized: bool) -> list[tuple[int, int, Added]]:
        found = []
        at = begin
        previous_end = begin
        while at < end:
            here = [token for token in tokens if token.normalized == normalized and text.startswith(token.content, at)]
            here = [token for token in here if at + len(token.content) <= end]
            if not here:
                at += 1
                continue
            longest = max(here, key=lambda token: len(token.content))
            start, stop = at, at + len(longest.content)
            while longest.lstrip and start > previous_end and text[start - 1] in WHITE_SPACE:
                start -= 1
            while longest.rstrip and stop < end and text[stop] in WHITE_SPACE:
                stop += 1
            found.append((start, stop, longest))
            previous_end = stop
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


def split_on(pattern: str) -> dict[str, object]:
    """Returns a Split on a pattern followed by a ByteLevel without its regex, as a tokenizer.json writes them.

    Args:
        pattern: The pattern.

    Returns:
        The pre-tokenizer.
    """
    split = {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    return {"type": "Sequence", "pretokenizers": [split, byte_level]}


def test_added_tokens_are_cut_out_as_hugging_face_s_passes_cut_them_by_every_call_and_every_two_part_stream(tmp_path):
    accepted = not_special = shared = holes = stripping = 0

    for seed in range(MODELS):
        model = generated_model(seed)
        added = model.added
        try:
            ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, model))
        except ValueError:
            # Two special tokens one of which begins the other, a token that is not special overlapping a special one
            # of its pass, or a token marked rstrip beside one of its pass that begins with white space, all refused.
            continue
        plain = matisse_tokenizer.load_tokenizer_json(written(tmp_path, model, with_added=False))
        accepted += 1
        shared += any(token.id < plain.n_vocab for token in added)
        holes += bool(model.raw)
        stripping += any(token.lstrip or token.rstrip for token in added)
        specials = [token for token in added if token.special]
        others = [token for token in added if not token.special]
        not_special += bool(others)

        assert ours.special_tokens_set == {token.content for token in specials}
        assert ours.max_token_value == max([plain.max_token_value] + [token.id for token in added])

        texts = generated_texts(seed, added)
        assert ours.decode_single_token_bytes(added[0].id) == added[0].content.encode("utf-8")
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
                if not any(token.lstrip or token.rstrip for token in cut):
                    assert ours.decode(expected) == text, case
            batch = ours.encode_batch(texts, allowed_special=allowed, disallowed_special=())
            assert batch == [reference_ids(plain, text, cut) for text in texts]

        for text in texts:
            expected = reference_ids(plain, text, others)
            assert ours.encode_ordinary(text) == expected, (seed, text)
            for split in range(len(text) + 1):
                assert streamed(ours, [text[:split], text[split:]]) == expected, (seed, text, split)

    assert accepted >= MODELS // 6
    assert not_special >= MODELS // 8
    assert shared >= 4
    assert holes >= 4
    assert stripping >= 4


def test_an_added_token_that_is_not_special_decodes_to_its_content_and_is_no_special_token(tmp_path):
    vocab = model_vocabulary([])
    added = [Added("<think>", len(vocab), False, False), Added("<|end|>", len(vocab) + 1, True, False)]
    ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, Model([], added, False, [])))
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
        matisse_tokenizer.load_tokenizer_json(written(tmp_path, Model([], overlapping, False, [])))
    ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, Model([], apart, False, [])))
    assert ours.encode("<t>", allowed_special="all") == [ord("<"), len(vocab) + 1]


def test_a_special_token_s_own_entry_is_an_ordinary_token_and_an_entry_outside_the_byte_map_a_hole(tmp_path):
    vocab = model_vocabulary([("a", "b")])
    added = [Added("ab", vocab["ab"], True, False), Added("a b", len(vocab), False, False)]
    ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, Model([("a", "b")], added, True, ["a b"])))
    ab, hole = vocab["ab"], len(vocab)

    assert ours.encode("ab", allowed_special="all") == [ab]
    assert ours.encode_ordinary("ab") == [ab]
    assert ours.encode_ordinary("ba b") == [ord("b"), hole]
    assert b"ab" in ours.token_byte_values() and b"" not in ours.token_byte_values()
    assert ours.decode_single_token_bytes(hole) == b"a b"
    assert ours.encode_single_token("ab") == ab
    assert ours.n_vocab == hole + 1


def test_an_empty_key_is_a_hole_no_text_reaches_whose_id_decoding_refuses(tmp_path):
    path = written(tmp_path, Model([("a", "b")], [], False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    # Whisper's files hold the empty key at 50256, below their added tokens.
    vocab = model_vocabulary([])
    vocab[""] = len(vocab)
    vocab[mapped("ab")] = len(vocab)
    document["model"]["vocab"] = vocab
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    empty, ab = vocab[""], vocab[mapped("ab")]

    assert ours.encode_ordinary("ab a") == [ab, ord(" "), ord("a")]
    assert b"" not in ours.token_byte_values()
    assert ours.n_vocab == ab + 1
    with pytest.raises(KeyError, match=str(empty)):
        ours.decode_single_token_bytes(empty)


def test_tokens_marked_lstrip_and_rstrip_take_white_space_under_a_roberta_processing(tmp_path):
    vocab = model_vocabulary([])
    added = [
        Added("<mask>", len(vocab), True, False, lstrip=True),
        Added("<|r|>", len(vocab) + 1, False, False, rstrip=True),
    ]
    path = written(tmp_path, Model([], added, False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["post_processor"] = {"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0]}
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    mask, stripping = len(vocab), len(vocab) + 1

    assert ours.encode("a 　\t<mask>b", allowed_special="all") == [ord("a"), mask, ord("b")]
    assert ours.encode_ordinary("a <mask>b") == list(b"a <mask>b")
    assert ours.encode_ordinary("<|r|> \n　x ") == [stripping, ord("x"), ord(" ")]
    assert ours.encode_ordinary("x<|r|>  ") == [ord("x"), stripping]
    for split in range(len("<|r|>  y")):
        assert streamed(ours, ["<|r|>  y"[:split], "<|r|>  y"[split:]]) == [stripping, ord("y")]


@pytest.mark.parametrize(
    "name, pre_tokenizer",
    [
        ("tekken", split_on(TEKKEN_PATTERN)),
        ("qwen2", split_on(QWEN2_PATTERN)),
        ("qwen2", split_on(STABLELM2_PATTERN)),
        ("qwen2", split_on(LING_PATTERN)),
        ("starcoder", DIGITS_THEN_BYTE_LEVEL),
        ("deepseek_v3", DEEPSEEK_V3_SPLITS),
        ("deepseek_coder", DEEPSEEK_CODER_SPLITS),
    ],
)
def test_a_file_under_a_pattern_without_a_rank_file_reads_by_its_name_which_get_encoding_does_not_know(
    tmp_path, name, pre_tokenizer
):
    vocab = model_vocabulary([("a", "b")])
    path = written(tmp_path, Model([("a", "b")], [Added("[INST]", len(vocab), True, False)], True, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["pre_tokenizer"] = pre_tokenizer
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)

    # Each pattern reads the space apart from the number, where GPT-2's would take the space and both digits as one
    # piece.
    assert ours.name == name
    assert ours.encode("[INST]ab 12", allowed_special="all") == [len(vocab), vocab["ab"], ord(" "), ord("1"), ord("2")]
    assert name not in matisse_tokenizer.list_encoding_names()
    with pytest.raises(ValueError, match=f"Unknown encoding {name}"):
        matisse_tokenizer.get_encoding(name)


def test_a_byte_the_vocabulary_lacks_is_dropped_from_its_piece_by_every_call_as_hugging_face_s_model_drops_it(tmp_path):
    path = written(tmp_path, Model([("a", "b")], [], False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    held = [byte for byte in range(256) if byte not in (ord("x"), 0xC3)]
    vocab = {byte_map()[byte]: index for index, byte in enumerate(held)}
    vocab[mapped("ab")] = len(vocab)
    document["model"]["vocab"] = vocab
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    text = "axb \u00e9 ab"
    # The pieces axb, " é" and " ab": x and the lead byte of é are dropped, so that a and b join across x.
    space, trail, ab = vocab[byte_map()[ord(" ")]], vocab[byte_map()[0xA9]], vocab[mapped("ab")]
    expected = [ab, space, trail, space, ab]

    assert ours.encode_ordinary(text) == expected
    assert ours.encode(text) == expected
    assert ours.decode_bytes(expected) == b"ab \xa9 ab"
    for chunks in (1, 2, 5):
        assert ours.encode_parallel(text, chunks) == expected
    for split in range(len(text) + 1):
        assert streamed(ours, [text[:split], text[split:]]) == expected


def test_under_an_nfc_normalizer_each_stretch_the_unmarked_tokens_leave_is_normalized_alone_by_every_call(tmp_path):
    vocab = model_vocabulary([])
    added = [Added("ae", len(vocab), False, False), Added("<x>", len(vocab) + 1, True, False)]
    path = written(tmp_path, Model([], added, False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["normalizer"] = {"type": "NFC"}
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    ae, x = len(vocab), len(vocab) + 1
    # e and the combining acute compose to \u00e9, two bytes; after the added token ae the acute composes with nothing.
    text = "<x>e\u0301 ae\u0301"
    expected = [x, 0xC3, 0xA9, ord(" "), ae, 0xCC, 0x81]

    assert ours.encode(text, allowed_special="all") == expected
    assert ours.encode_ordinary("e\u0301 ae\u0301") == expected[1:]
    assert ours.decode_bytes(ours.encode_ordinary("e\u0301")) == "\u00e9".encode("utf-8")
    for chunks in (1, 2, 5):
        assert ours.encode_parallel(text, chunks, allowed_special="all") == expected
    plain = "e\u0301 ae\u0301"
    for split in range(len(plain) + 1):
        assert streamed(ours, [plain[:split], plain[split:]]) == expected[1:]

    document["added_tokens"][1]["normalized"] = True
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="is marked normalized under the file's normalizer"):
        matisse_tokenizer.load_tokenizer_json(path)


def test_the_kept_prefix_holds_where_added_tokens_are_cut_out_and_refuses_those_that_strip_white_space(tmp_path):
    seeded = random.Random(31)
    kept_cases = refused = 0

    for seed in range(MODELS):
        model = generated_model(seed)
        try:
            ours = matisse_tokenizer.load_tokenizer_json(written(tmp_path, model))
        except ValueError:
            continue
        specials = [token for token in model.added if token.special]
        others = [token for token in model.added if not token.special]
        texts = generated_texts(seed, model.added)
        for allowed in ({token.content for token in subset} for subset in (specials[:0], specials[:1], specials)):
            cut = [token for token in model.added if token.content in allowed] + others
            for text in texts:
                tokens = ours.encode(text, allowed_special=allowed, disallowed_special=())
                changed = seeded.randint(0, len(text))
                if any(token.lstrip or token.rstrip for token in cut):
                    with pytest.raises(ValueError, match="is marked (lstrip|rstrip)"):
                        ours.kept_prefix(text, tokens, changed, allowed_special=allowed)
                    refused += 1
                    continue
                kept, start = ours.kept_prefix(text, tokens, changed, allowed_special=allowed)
                assert start <= changed
                head = text[:changed]
                for new_text in [head, text] + [head + other for other in texts[:6]]:
                    rest = ours.encode(new_text[start:], allowed_special=allowed, disallowed_special=())
                    expected = ours.encode(new_text, allowed_special=allowed, disallowed_special=())
                    assert tokens[:kept] + rest == expected, (seed, text, changed, new_text, sorted(allowed))
                    kept_cases += 1

    assert kept_cases >= 1000
    assert refused >= 10


def test_the_kept_prefix_refuses_a_normalizer_and_a_vocabulary_that_lacks_a_byte(tmp_path):
    vocab = model_vocabulary([])
    path = written(tmp_path, Model([], [Added("ae", len(vocab), False, False)], False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["normalizer"] = {"type": "NFC"}
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    with pytest.raises(ValueError, match="has a normalizer"):
        ours.kept_prefix("ab", ours.encode("ab"), 2)

    path = written(tmp_path, Model([], [], False, []))
    document = json.loads(path.read_text(encoding="utf-8"))
    held = [byte for byte in range(256) if byte != 0xC3]
    document["model"]["vocab"] = {byte_map()[byte]: index for index, byte in enumerate(held)}
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    ours = matisse_tokenizer.load_tokenizer_json(path)
    with pytest.raises(ValueError, match="is no token"):
        ours.kept_prefix("ab", ours.encode("ab"), 2)
