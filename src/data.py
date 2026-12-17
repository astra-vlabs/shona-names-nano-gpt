"""Data loading and preprocessing for Shona names."""

import re


def load_and_clean_names(path: str) -> list[str]:
    """Load names from file and split alternatives into separate entries.

    Handles formats like:
      - "Betserai or Batsirai" -> ["Betserai", "Batsirai"]
      - "Chisvisa, Chisviso" -> ["Chisvisa", "Chisviso"]
      - "Chao (also Chavo, Chawo)" -> ["Chao", "Chavo", "Chawo"]
      - "Fisa (synonymous with Svisa)" -> ["Fisa", "Svisa"]
    """
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            names.extend(_parse_line(line))

    # Deduplicate while preserving order, normalize to title case
    seen = set()
    unique = []
    for name in names:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            unique.append(name.title())
    return unique


def _parse_line(line: str) -> list[str]:
    """Extract all name variants from a single line."""
    # Remove parenthetical "also ..." or "synonymous with ..."
    also_match = re.search(r"\(also\s+(.+?)\)", line)
    syn_match = re.search(r"\(synonymous with\s+(.+?)\)", line)

    # Get the main part (before any parenthetical)
    main_part = re.sub(r"\s*\(.*?\)", "", line).strip()

    results = []

    # Split main part by " or " and ", "
    for segment in re.split(r"\s+or\s+|,\s*", main_part):
        segment = segment.strip()
        if segment:
            results.append(segment)

    # Add alternatives from parentheticals
    if also_match:
        for alt in re.split(r",\s*", also_match.group(1)):
            alt = alt.strip()
            if alt:
                results.append(alt)

    if syn_match:
        for alt in re.split(r",\s*", syn_match.group(1)):
            alt = alt.strip()
            if alt:
                results.append(alt)

    return results
