# **Matisse**

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-23-blue.svg" alt="C++23">
  <img src="https://github.com/nnidhogg/matisse/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://github.com/nnidhogg/matisse/actions/workflows/codeql.yml/badge.svg" alt="CodeQL">
  <img src="https://codecov.io/gh/nnidhogg/matisse/branch/master/graph/badge.svg" alt="Coverage">
  <img src="https://img.shields.io/github/license/nnidhogg/matisse?color=green" alt="License">
  <img src="https://img.shields.io/github/v/release/nnidhogg/matisse?sort=semver" alt="Release">
  <a href="https://doi.org/10.5281/zenodo.23782291">
    <img src="https://zenodo.org/badge/1422531956.svg" alt="DOI">
  </a>
</p>

`matisse` is a **C++23 library** that reads the definition of a **real tokenizer**, decides where its output can be
**cut with certainty**, and **encodes text in parallel** by cutting only there, with token ids byte-identical to the
sequential encoding. It does this for **GPT-2**, **cl100k_base**, **o200k_base**, **Llama 3**, **Tekken**, **Qwen2**,
**StarCoder**, **DeepSeek-V3** and **DeepSeek Coder**, whose deployed pre-tokenizer patterns have exact verifiers. It is
not a general tokenizer library: it trains nothing, applies no normalizer but NFC and the identity, and does not try to
match Hugging Face's feature surface. Its product is exactness against the reference tokenizer, shown on pinned
vocabularies and corpora and on every code point under the Unicode 16.0.0 tables it pins, the version tiktoken's regex
engine reads: a text holding a code point whose class differs between Unicode versions can be segmented differently by
an engine with tables of another version, as [docs/limits.md](docs/limits.md) describes.

matisse is built on **[`munch`](https://github.com/nnidhogg/munch)**, and the two divide the work by one test: whether a
piece would make sense if no LLM existed. munch keeps the general constructions, the verifier framework and the
decisions on abstract inputs, merge tables and vocabularies among them. Everything about a specific tokenizer is here:
reading its files and special tokens, the vendor pre-tokenizer verifiers tied to a regex and to an engine's Unicode
tables, and the runtime with its token ids, normalizers and special-token cuts.

## **Status**

The version is 2.0.0, and matisse depends on munch 3.2.0, the release its submodule is pinned to. It loads GPT-2's
encoder.json and vocab.bpe, tiktoken rank files and Hugging Face tokenizer.json files, and it encodes text under GPT-2,
cl100k_base, o200k_base, Llama 3, Tekken, Qwen2, StarCoder, DeepSeek-V3 and DeepSeek Coder sequentially, in parallel at
certified cuts and as a stream, with the vendors' special tokens cut out where they are allowed and a tokenizer.json's
other added tokens cut out always, keeps the ids that every change of a text from a byte on leaves in place, and decodes
ids back to bytes; validate decides each pattern's certified windows and those of a byte-level merge table without a
pre-tokenizer, and `matisse-audit` reports them for a rank file or a tokenizer.json. The ids are held to the vendors' on
pinned vocabularies, fixtures and corpora, with the classes of code points pinned to Unicode 16.0.0, tiktoken's version.
How the libraries fit together and the decisions behind them are in [docs/design.md](docs/design.md), how each is called
is in [docs/usage.md](docs/usage.md), and what every call guarantees is in [docs/limits.md](docs/limits.md).

## **Libraries**

Five stage libraries hold nothing of a specific tokenizer and take its description as data:

- **load** reads a tokenizer's files, GPT-2's encoder.json and vocab.bpe, a tiktoken rank file or a Hugging Face
  tokenizer.json, into one definition held in raw bytes, refusing whatever it cannot take exactly.
- **pretok** holds the pre-tokenizers over a pattern description, the ordered alternatives with their languages and
  gates and the class alphabet: the classes of a text, the runtime segmenter, and the construction of the pattern's
  verifier for munch.
- **validate** decides which class windows certify a cut, at which origin and with which right context, and measures how
  many anchors they supply on an input; for a byte-level merge table without a pre-tokenizer, it decides which windows
  of the table the caller names certify a cut.
- **normalize** applies NFC as Hugging Face applies it, over tables of Unicode 9.0.0, which load needs to decide the
  overlap of two tokens a file marks `normalized` and encode to read a text under a normalizer.
- **encode** is the runtime, a sequential, a parallel and a streaming encoder, the parallel one's ids identical at every
  chunk count, the ids a changed text keeps, and the piece cache a caller keeps across its calls.

Each tokenizer is a small library of its own beside them, holding its pattern description and the pattern's spelling,
its Unicode class tables, the vendor's special tokens and its tests, and a consumer that encodes under one tokenizer
links its library, which brings load and pretok, beside encode, which brings validate, as `matisse::cl100k
matisse::encode` for cl100k:

- **gpt2** describes GPT-2's pattern, whose files load reads from encoder.json and vocab.bpe, from a tiktoken rank file
  or from its tokenizer.json.
- **cl100k** describes cl100k_base's pattern, whose tiktoken rank file load reads with the special tokens it supplies.
- **o200k** describes o200k_base's pattern over its 30 classes, whose tiktoken rank file load reads with the special
  tokens it supplies, and a tokenizer.json under it.
- **llama3** describes Llama 3's pattern, which is cl100k's as tiktoken shipped it before the possessive rewrite; load
  reads its rank file with the 256 special tokens it supplies, and under it Llama 3's tokenizer.json and the cl100k
  conversions on the Hugging Face Hub, which carry that pattern.
- **tekken** describes Tekken's pattern over its 13 classes, o200k's without the contraction suffixes and with single
  numbers, under which load reads Mistral NeMo's tokenizer.json and those of the models built on its tokenizer; no rank
  file is published under it, so it supplies no special tokens.
- **qwen2** describes Qwen2's pattern, Llama 3's with single numbers, over cl100k's classes, under which load reads
  Qwen2.5's, Qwen3's and Hunyuan's tokenizer.json files, and StableLM 2's and Ling's, which spell the pattern otherwise;
  it supplies no special tokens either.
- **starcoder** describes StarCoder's pre-tokenizer, a Digits that makes every number a piece of its own followed by
  GPT-2's ByteLevel, as one pattern over GPT-2's classes and a class of the numbers of Unicode 17.0.0 that 16.0.0 lacks,
  under which load reads StarCoder2's, Granite 3.0's, SmolLM's and SmolLM2's tokenizer.json files; it supplies no
  special tokens either.
- **deepseek_v3** describes DeepSeek-V3's pre-tokenizer, three Splits run in sequence, as one pattern over its 12
  classes, under which load reads DeepSeek-V3's and DeepSeek-R1's tokenizer.json files; it supplies no special tokens
  either.
- **deepseek_coder** describes DeepSeek Coder's pre-tokenizer, four Splits and a Digits run in sequence, as one pattern
  over its 10 classes, the numbers read at Unicode 17.0.0 as StarCoder's are, under which load reads DeepSeek Coder's
  tokenizer.json files; it supplies no special tokens either.

The **lookup** library finds the tokenizer libraries by name, for the command line and any choice made at run time.

A further tokenizer is added as a new directory under `libs/` with no change to the stage libraries, as
[docs/design.md](docs/design.md) describes.

## **Getting Started**

### **Requirements**

- A C++23 compiler; GCC and Clang on Linux are the toolchains built and tested (GCC 13.3 and Clang 19 in CI), on x86-64
  and 64-bit ARM. Clang 18 and older cannot compile munch's tokenizer, which matisse builds against.
- CMake 3.20.6 or later.
- munch and hopper as the git submodules under `external/munch` and `external/hopper`, each checked out at the release
  matisse builds against, hopper for its JSON parser, which reads tokenizer.json; googletest beside them for the tests,
  and Boost's header-only container_hash, which munch fetches and the encoder builds with; an installed matisse does not
  depend on it. Everything else is the standard library.

### **Building the Project**

```bash
git clone --recurse-submodules https://github.com/nnidhogg/matisse
cd matisse
cmake -S . -B build
cmake --build build -j 8
```

The default `CMAKE_BUILD_TYPE` is `Release` when unset.

## **A First Encoding**

A complete program, from a rank file to its ids and back, takes the path of cl100k_base.tiktoken, decides the pattern's
report once, allows `<|endoftext|>` and encodes a text sequentially and in four chunks:

```cpp
#include <iostream>
#include <string>
#include <vector>

#include <matisse/cl100k/tokenizer.hpp>
#include <matisse/encode/encoder.hpp>
#include <matisse/load/definition.hpp>
#include <matisse/validate/report.hpp>

using namespace matisse;

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: first cl100k_base.tiktoken\n";

        return 1;
    }

    // The rank file names neither its pattern nor its special tokens, so the cl100k library supplies both.
    auto definition{load::read_tiktoken(argv[1], cl100k::specials())};

    // Decided once per pattern, in about two seconds for cl100k at the default width of five; the report holds the
    // pattern, which the encoder segments by.
    const auto report{validate::validate(cl100k::pattern())};

    const std::vector<std::string> allowed{"<|endoftext|>"};

    const encode::Encoder encoder{std::move(definition), report, validate::Inventory::factorization, allowed};

    const std::string text{"Hello, world!<|endoftext|>"};

    for (const auto id : encoder.encode(text))
    {
        std::cout << id << ' ';
    }

    std::cout << '\n' << encoder.decode(encoder.encode_parallel(text, 4)) << '\n';

    return 0;
}
```

It prints `9906 11 1917 0 100257`, the special token's id last, and then the text again, decoded from the parallel ids,
and a CMake project builds it by linking the cl100k library and encode:

```cmake
add_subdirectory(matisse)
add_executable(first first.cpp)
target_link_libraries(first PRIVATE matisse::cl100k matisse::encode)
```

## **Python**

matisse-tokenizer, imported as `matisse_tokenizer`, puts the encoder behind tiktoken's interface for GPT-2, cl100k_base,
o200k_base and Llama 3, with tiktoken's ids, so that `import matisse_tokenizer as tiktoken` serves tiktoken's common
calls, and reads a Hugging Face tokenizer.json under its pattern with Hugging Face's ids. It is built from this
repository with `pip install .`. PyPI holds its release 0.1.0, installed with `pip install matisse-tokenizer` and built
from matisse 2.0.0's code. That release has neither `Encoding.kept_prefix()` nor the encodings tekken, qwen2, starcoder,
deepseek_v3 and deepseek_coder, and it reads a tokenizer.json as matisse 2.0.0 does; the package's next release brings
both and this repository's reader to PyPI. [docs/python.md](docs/python.md) lists its calls, the places where it refuses
or differs from tiktoken, and its measured performance beside matisse's C++ encoder, tiktoken and Hugging Face
tokenizers.

## **Documentation**

- [docs/design.md](docs/design.md): what matisse is and is not, how its libraries fit together, the decisions behind
  each of them with their reasons, how exactness is guaranteed and tested against the real tokenizers, what matisse
  needs from munch, and the questions still open.
- [docs/usage.md](docs/usage.md): consuming matisse from CMake; loading a definition; choosing a tokenizer by its
  library or by name; validating a pattern and a merge table without one; encoding sequentially, with a kept cache and
  in parallel; streaming; describing a pattern; the `matisse-audit` command line.
- [docs/limits.md](docs/limits.md): the library's scope, what every call guarantees, and the escape hatches.
- [docs/python.md](docs/python.md): the Python package, matisse-tokenizer: installing and building it, its tiktoken
  interface, where it refuses or differs from tiktoken, the vocabulary cache, the reports it ships, threads, its
  performance and its tests.
- [docs/benchmarks.md](docs/benchmarks.md): the ids matisse gives on fourteen corpora beside tiktoken, Hugging Face
  tokenizers and the bpe crate, how fast each encodes on one core, on short prompts and in parallel, the profile of
  matisse's encoding, and the commands that reproduce them.

The theory matisse builds on is in munch's technical reports, listed in the [munch
README](https://github.com/nnidhogg/munch) by their arXiv identifiers:
[arXiv:2608.03473](https://arxiv.org/abs/2608.03473), [arXiv:2608.09761](https://arxiv.org/abs/2608.09761),
[arXiv:2609.10600](https://arxiv.org/abs/2609.10600), [arXiv:2610.08854](https://arxiv.org/abs/2610.08854), which holds
the verifiers matisse's certificates are decided on, and [arXiv:2610.30168](https://arxiv.org/abs/2610.30168), which
brings every tokenizer with a finite verifier, byte-pair dictionaries among them, under the same decisions.

## **Testing**

Each library under `libs/` has a GoogleTest suite in a `tests/` subdirectory, registered with CTest:

```bash
ctest --test-dir build --timeout 300 --output-on-failure
```

Tests and warnings-as-errors are enabled by default only when matisse is the top-level project; a build consuming
matisse through `add_subdirectory` opts in with `-DMATISSE_BUILD_TESTS=ON` or `-DMATISSE_WERROR=ON`.

The vocabulary files the loaders' and the encoder's tests read, GPT-2's gpt2-vocab.json and gpt2-merges.txt,
cl100k_base.tiktoken, o200k_base.tiktoken and llama3.tiktoken, are not in the tree. A directory holding them is named
with `-DMATISSE_VOCAB_DIR=DIR`, each file is held to the SHA-256 docs/design.md gives, and the tests that need them skip
when no directory is named; nothing is fetched at test time.

The corpus probe and the bench in `tools/probes` register with CTest when the vocabulary directory holds every pinned
file, Llama 3's included, the probe on generated texts and the bench for one pass on a sample.
`-DMATISSE_CORPUS_DIR=DIR` names a directory of the corpora of [docs/benchmarks.md](docs/benchmarks.md), which are not
in the tree either and which the page says how to build: it adds the probe on the three corpora of the test strategy,
and each tokenizer's tests hold matisse's ids of every corpus the directory holds to the vendors', whose digests
libs/load/tests/data/vendors_reference.txt records, skipping by name the corpora the directory lacks.

tools/unicode/check_tiktoken.py holds the class tables to tiktoken's and is run with the newest tiktoken. Given the
vocabulary directory, it requires tiktoken to read every code point the tables leave out of their sets as matisse does,
and given a build's `matisse_corpus` and corpora besides, it holds matisse's ids to tiktoken's on every Unicode scalar
value in five contexts and on each corpus, as [docs/design.md](docs/design.md) describes.

Four libFuzzer harnesses under `tools/fuzz/` feed arbitrary bytes to the tiktoken reader, the GPT-2 reader and the
tokenizer.json reader, a `std::invalid_argument` being a loader's answer to a file it cannot take exactly, and arbitrary
well-formed UTF-8 to the encoder, holding `encode_parallel()` to `encode()` at a chunk count drawn from the input; a
crash, a sanitizer report, a violated property or a hang is a finding. They read no vocabulary file, the encoder's
definition being built in its harness, and build in a dedicated tree configured with Clang and
`-DMATISSE_BUILD_FUZZER=ON`, which instruments the whole tree, the munch and hopper submodules included, and CI runs
each for a bounded minute on every push to master and every pull request against it.

## **Versioning and Stability**

matisse follows semantic versioning from 1.0.0 on, munch's rule: a minor release adds and never removes or renames on
the stable surface, and a major release is the only place a name disappears. The stable surface is the following, under
the contracts their headers and [docs/limits.md](docs/limits.md) state. It holds load's `Token_id_t`, `Merge_rule`,
`Special_token`, `Definition`, `read_gpt2()`, `read_tiktoken()`, `read_tokenizer_json()` and
`tokenizer_json_spelling()`; pretok's `Code_point_set`, `Alphabet`, `Alternative`, `Pattern`, `Class_t`, `Class_table`
with its constructor, `symbols()` and `classes()`, `classes_of()`, `Segmenter` with its constructor and `boundaries()`,
`split_verifier()` and `factorization_lexer()`; validate's `Inventory`, `default_width`, `Certified_window`,
`Window_table`, `Report`, `validate()`, `render()`, `json()`, `Gaps`, `Anchors`, `Supply`, `supply()`, `supply_json()`,
`supply_section()`, `Merge_window`, `validate_merges()`, `render_merges()` and `merges_json()`; encode's `Encoder` with
its constructor, both `encode()`, `chunk_boundaries()`, `encode_parallel()`, `decode()`, `definition()` and `allowed()`,
`Piece_cache` with its constructor, the bounds `piece_cache_capacity` and `longest_cached_piece`, `Stream_encoder` with
its constructor, `push()` and `finish()`, and `Prefix_keeper` with its constructor and `kept_prefix()`, which returns a
`Kept_prefix`; each tokenizer library's `pattern()`, `spelling()` and `specials()`, and qwen2's `spellings()`; lookup's
`Tokenizer`, `Tokenizer::spellings`, `tokenizers()` and `tokenizer()`; the `matisse-audit` command line with its JSON
document, as munch puts `munch-audit` on its surface; and normalize's `nfc()` and `last_boundary()`, load's
`Normalization` and `Definition::normalizer`, and encode's `Encoder::normalized()`. The class tables are pinned to
Unicode 16.0.0, StarCoder's and DeepSeek Coder's `char::is_numeric` to Unicode 17.0.0, that of the wheels of Hugging
Face tokenizers 0.23.2 and 0.23.3, and the normalization tables to Unicode 9.0.0, as [docs/limits.md](docs/limits.md)
describes, and moving a pin can change the ids of a text that holds a code point whose class or normalization differs
between the two versions, so a pin moves only in a major release.

The classes the encoders are built from, `Merger`, `Backtracker`, `Join_table`, `Spelling_table`, `Short_pieces`,
`Token_trie`, `Window_index`, `Verifier_table`, `Live_runs`, `Spelling_finder`, `Cut_finder` and `Token_finder`, and
pretok's `Piece_scanner` and `automata` kit, which builds the verifier, are installed only because every header of a
library lives under include, as munch keeps none under src; they serve the pipeline and may change in minor releases. So
may the five accessors through which an `Encoder` serves the streaming encoder and the prefix keeper, `merger()`,
`cuts()`, `windows()`, `class_table()` and `token_finder()`, the `serves()`, `find()` and `store()` through which a
`Piece_cache` serves the encoders, the `piece_end()` through which a `Segmenter` serves the encoder and the `classed()`
through which a `Class_table` serves the scanner, validate's `json_string()` and `plural()`, which serve the renderings,
and its `serialize()` and `deserialize()`, which serve the Python package. The corpus probe and the bench under
`tools/probes` and the prose in `docs/` carry no compatibility promise, and performance numbers are measurements, not
contracts.

**Targets and headers.** The surface includes how a consumer reaches it: the CMake targets `matisse::load`,
`matisse::pretok`, `matisse::validate`, `matisse::encode`, `matisse::gpt2`, `matisse::cl100k`, `matisse::o200k`,
`matisse::llama3`, `matisse::lookup`, `matisse::tekken`, `matisse::qwen2`, `matisse::starcoder`, `matisse::deepseek_v3`,
`matisse::deepseek_coder` and `matisse::normalize`, with the umbrella `matisse::matisse` that links them all, the same
names under `add_subdirectory` and in an installed package, and the include paths of the headers that declare the
surface, `matisse/load/definition.hpp`, `matisse/pretok/pattern.hpp`, `classes.hpp`, `segmenter.hpp` and `verifier.hpp`,
`matisse/validate/report.hpp`, `supply.hpp` and `merges.hpp`, `matisse/encode/encoder.hpp`, `piece_cache.hpp`,
`stream_encoder.hpp` and `prefix_keeper.hpp`, each tokenizer's `matisse/<name>/tokenizer.hpp`,
`matisse/lookup/tokenizers.hpp` and `matisse/normalize/nfc.hpp`. A target is renamed or a header moved only in a major
release, as munch's 3.0.0 moved its verifier to a library and an include path of its own. matisse's 3.0.0 renames its
command line: the program 1.0.0 and 2.0.0 shipped as `matisse-validate` is `matisse-audit`, as munch names
`munch-audit`, built from tools/audit by the target `matisse_audit_cli` where it was built from tools/validate by
`matisse_validate_cli`, while the validate library keeps its name, its headers and its target `matisse::validate`.

**Copies and moves.** An `Encoder` is copied and moved and never assigned to, both assignments deleted, since nothing
changes it after construction: a copy is an encoder of its own, which refuses a piece cache made for the original. A
`Report` is copied and moved whole, a move copying its `const` members, and never assigned to, so it keeps the pattern
its window tables were decided of. A `Piece_cache`, a `Stream_encoder` and a `Prefix_keeper` borrow their encoder, are
copied and moved and are not assigned to: a copy borrows the same encoder, a copied cache holds the same pieces, and a
copied stream reads on from where the original stood, apart from it. A cache, a stream or a keeper reads the encoder
object it was made for, so that encoder must outlive it and must not be moved while it is in use. An `Encoder`, a
`Piece_cache`, a `Stream_encoder` or a `Prefix_keeper` that has been moved from may only be destroyed: none of the four
can be assigned a fresh value, and no other call on one is defined.

**Errors.** A function refuses content it cannot take with `std::invalid_argument`, the message naming what it refuses,
among them ill-formed UTF-8 at its byte offset, a definition the merge cannot take, a special token the definition does
not hold, a special or added token whose spelling is empty or whose id is that of an ordinary token spelled otherwise,
two of them that share a spelling, one whose spelling is not UTF-8, a pattern that is not total and a piece cache made
for another encoder. `decode()` refuses an id that names no token with `std::out_of_range`, naming the id and its index,
as munch's `Mode_lexer` refuses an index that names no mode. A file that cannot be read is refused with
`std::runtime_error`, and a piece of 2^32 bytes or longer with `std::length_error` naming its length, a stream counting
only the bytes of a piece after the ids it has returned, together with the rest of a token that the test of a boundary
merges after them. Nothing is repaired or guessed, as [docs/limits.md](docs/limits.md) describes.

**Platforms.** The promise is munch's, on a little-endian processor: 64-bit Linux with GCC 13 or later and Clang 19 or
later, source compatibility within a major version and no ABI promise. The encoder packs its short pieces as a
little-endian processor reads them, and the library refuses to build for a processor of another byte order. Source
compatibility covers the names on the stable surface, which keep compiling, and as in munch taking the address of a
library function, or naming one of its template specializations, is outside it, since a minor version may add overloads
to a name. Where munch's promise says nothing of a struct's members, matisse's is narrower from 3.0.0 on: a minor
release may add data members at the end of a struct on the stable surface. Code that names the members, by member access
or designated initializers, is unaffected, and so is a positional initializer that lists the members of an earlier
release, the new ones taking their defaults, while a structured binding over a library struct, which must name every
member, no longer compiles, and is outside the promise. CI builds and tests on x86-64 and ARM64 and runs the address,
undefined-behavior and thread sanitizers and the fuzz harnesses on x86-64. The munch submodule is pinned to a release,
3.2.0 at this version, and so is the hopper submodule, 1.0.0, and a matisse release names the munch release it was built
and tested against; the `Segmenter` runs a `munch::dfa::Simulator`, from the layer munch keeps outside its stable
surface, so matisse's promise holds with the munch release it names.

## **License**

MIT, see [LICENSE](LICENSE). The generated Unicode class and normalization tables and the database files normalize's
tests read derive from the Unicode Character Database and are used under the Unicode License v3; the complete notice is
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), installed alongside the package. The Python package's extension
module links nanobind and the tsl::robin_map it carries statically, under the BSD 3-Clause and MIT licenses, whose
notices are in the same file, which every wheel carries.

The vendors' vocabulary files are not part of matisse. GPT-2's encoder.json and vocab.bpe are OpenAI's under the
modified MIT license of the gpt-2 repository, tiktoken's rank files are OpenAI's under the MIT license of the tiktoken
repository, and Llama 3's tokenizer.model is Meta's under the Llama 3 Community License; you obtain each from its vendor
under those terms, and matisse holds only their SHA-256 digests, the vendors' pre-tokenizer patterns and the spellings
of their special tokens.

## **Author**

Developed and maintained by **Nicklas Nidhögg**, [nnidhogg](https://github.com/nnidhogg) on GitHub.
