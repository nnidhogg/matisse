#!/usr/bin/env python3
"""Generates the tables of canonical normalization from the Unicode Character Database: the canonical combining class of
every code point that has one, the full canonical decomposition of every code point that has one, the primary
composites by their two parts, and the starters before which no boundary of NFC stands.

Reads UnicodeData.txt and CompositionExclusions.txt, published at https://www.unicode.org/Public/<version>/ucd/, and
emits one table file for the database it is given. The decompositions are the canonical mappings of UnicodeData.txt
applied until none applies, the Hangul syllables left out, since they decompose by arithmetic. A primary composite is a
code point whose canonical mapping is two code points and which is not excluded from composition: not listed in
CompositionExclusions.txt, not a singleton, whose mapping is one code point, and not a non-starter decomposition, a
starter whose mapping begins with a non-starter or a non-starter that has a mapping. The starters without a boundary
before them are those of combining class zero that an NFC can change or that can compose with the code point before
them: every code point excluded from composition, every second part of a primary composite, and the Hangul vowels and
trailing consonants U+1161 to U+1175 and U+11A8 to U+11C2, which compose by arithmetic. The generated file is checked
in, so building matisse never touches the network.

normalize's src/normalization_tables.inc is pinned to Unicode 9.0.0, the version of the tables of
unicode-normalization-alignments 0.1.12, which Hugging Face tokenizers 0.23.3 normalizes with:

    tools/unicode/generate_normalization.py --version 9.0.0 UnicodeData.txt CompositionExclusions.txt \\
        libs/normalize/src/normalization_tables.inc

Pass --version to require the database to be a given version; UnicodeData.txt names none, so the version is
CompositionExclusions.txt's.

Usage: tools/unicode/generate_normalization.py [--version X.Y.Z] <UnicodeData.txt> <CompositionExclusions.txt>
       <output.inc>
"""

import hashlib
import re
import sys
from pathlib import Path

HANGUL_FIRST = 0xAC00
HANGUL_COUNT = 11172
VOWELS = (0x1161, 0x1175)
TRAILING = (0x11A8, 0x11C2)


def unicode_data(lines: list[str]) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Reads the combining class of every code point whose class is not zero and the canonical mapping of every code
    point that has one, a range's first and last lines standing for every code point between them."""
    classes, mappings = {}, {}

    for line in lines:
        fields = line.split(";")

        if len(fields) != 15:
            raise ValueError(f"a line of {len(fields)} fields: {line!r}")

        point, name, combining, mapping = int(fields[0], 16), fields[1], int(fields[3]), fields[5]

        if name.endswith((", First>", ", Last>")) and (combining or mapping):
            raise ValueError(f"a range with a class or a mapping: {line!r}")

        if combining:
            classes[point] = combining

        if mapping and not mapping.startswith("<"):
            mappings[point] = [int(part, 16) for part in mapping.split()]

    return classes, mappings


def exclusions(lines: list[str]) -> set[int]:
    """Reads the code points CompositionExclusions.txt lists, one or a range per line."""
    pattern = re.compile(r"^([0-9A-F]+)(?:\.\.([0-9A-F]+))?\s*(?:#|$)")

    points = set()

    for line in lines:
        if match := pattern.match(line):
            first = int(match.group(1), 16)
            last = int(match.group(2), 16) if match.group(2) else first

            points.update(range(first, last + 1))

    if not points:
        raise ValueError("no code point is excluded")

    return points


def version_of(lines: list[str], stem: str) -> str:
    match = re.match(r"# " + stem + r"-(\d+\.\d+\.\d+)\.txt", lines[0])

    if not match:
        raise ValueError(f"first line does not name the {stem} database version")

    return match.group(1)


def decomposed(point: int, mappings: dict[int, list[int]]) -> list[int]:
    """Returns the full canonical decomposition of a code point, its mapping applied until none applies."""
    if point not in mappings:
        return [point]

    return [part for mapped in mappings[point] for part in decomposed(mapped, mappings)]


def ranges_of(points: set[int]) -> list[tuple[int, int]]:
    """Returns a set of code points as the ranges it is made of, ascending and apart."""
    out = []

    for point in sorted(points):
        if out and out[-1][1] == point - 1:
            out[-1] = (out[-1][0], point)
        else:
            out.append((point, point))

    return out


def main() -> None:
    arguments = sys.argv[1:]

    required = None

    if arguments and arguments[0] == "--version":
        if len(arguments) < 2:
            sys.exit(__doc__)

        required, arguments = arguments[1], arguments[2:]

    if len(arguments) != 3:
        sys.exit(__doc__)

    raw = [Path(argument).read_bytes() for argument in arguments[:2]]

    data, excluded_lines = (text.decode("utf-8").splitlines() for text in raw)

    output = Path(arguments[2])

    version = version_of(excluded_lines, "CompositionExclusions")

    if required is not None and version != required:
        raise ValueError(f"the database is Unicode {version}, and {required} was asked for")

    classes, mappings = unicode_data(data)

    listed = exclusions(excluded_lines)

    # Full_Composition_Exclusion: the listed exclusions, the singletons and the non-starter decompositions.
    singletons = {point for point, mapping in mappings.items() if len(mapping) == 1}

    non_starters = {
        point for point, mapping in mappings.items()
        if classes.get(point, 0) != 0 or classes.get(mapping[0], 0) != 0
    }

    excluded = listed | singletons | non_starters

    composites = {
        (mapping[0], mapping[1]): point for point, mapping in mappings.items()
        if len(mapping) == 2 and point not in excluded
    }

    seconds = {second for _, second in composites}

    jamo = set(range(VOWELS[0], VOWELS[1] + 1)) | set(range(TRAILING[0], TRAILING[1] + 1))

    no_boundary = {point for point in excluded | seconds | jamo if classes.get(point, 0) == 0}

    full = {point: decomposed(point, mappings) for point in sorted(mappings)}

    if any(HANGUL_FIRST <= point < HANGUL_FIRST + HANGUL_COUNT for point in full):
        raise ValueError("a Hangul syllable has a mapping of UnicodeData.txt")

    class_ranges = []

    for point in sorted(classes):
        value = classes[point]

        if class_ranges and class_ranges[-1][1] == point - 1 and class_ranges[-1][2] == value:
            class_ranges[-1] = (class_ranges[-1][0], point, value)
        else:
            class_ranges.append((point, point, value))

    flat = []

    entries = []

    for point, parts in full.items():
        entries.append((point, len(flat), len(parts)))

        flat.extend(parts)

    names = ["UnicodeData.txt", "CompositionExclusions.txt"]

    sources = "\n".join(
        f"// Source: https://www.unicode.org/Public/{version}/ucd/{name}\n"
        f"// Source SHA-256: {hashlib.sha256(bytes_).hexdigest()}"
        for name, bytes_ in zip(names, raw)
    )

    def array(type_name: str, name: str, rows: list[str]) -> str:
        body = "\n".join(f"        {row}," for row in rows)

        return f"constexpr std::array<{type_name}, {len(rows)}> {name}{{{{\n{body}\n}}}};\n"

    header = (
        f"// Generated by tools/unicode/generate_normalization.py from the Unicode {version} database; do not edit.\n"
        f"{sources}\n"
        "// The tables derive from the Unicode Character Database, (c) Unicode, Inc., used under the Unicode\n"
        "// License v3; the complete notice is in THIRD_PARTY_NOTICES.md at the repository root.\n"
        "\n"
        f'constexpr std::string_view normalization_unicode_version{{"{version}"}};\n'
        "\n"
    )

    tables = [
        array("Combining_class_range", "combining_classes",
              [f"{{.first = 0x{first:X}, .last = 0x{last:X}, .value = {value}}}"
               for first, last, value in class_ranges]),
        array("Decomposition", "decompositions",
              [f"{{.point = 0x{point:X}, .first = {first}, .length = {length}}}" for point, first, length in entries]),
        array("char32_t", "decomposed_points", [f"0x{point:X}" for point in flat]),
        array("Composition", "compositions",
              [f"{{.first = 0x{first:X}, .second = 0x{second:X}, .composite = 0x{composite:X}}}"
               for (first, second), composite in sorted(composites.items())]),
        array("Point_range", "no_boundary_ranges",
              [f"{{.first = 0x{first:X}, .last = 0x{last:X}}}" for first, last in ranges_of(no_boundary)]),
    ]

    output.write_text(header + "\n".join(tables), encoding="utf-8", newline="\n")

    print(f"Unicode {version}: {len(class_ranges)} combining class ranges ({len(classes)} code points), "
          f"{len(entries)} decompositions ({len(flat)} code points), {len(composites)} compositions, "
          f"{len(ranges_of(no_boundary))} ranges ({len(no_boundary)} starters) without a boundary before them "
          f"-> {output}")


if __name__ == "__main__":
    main()
