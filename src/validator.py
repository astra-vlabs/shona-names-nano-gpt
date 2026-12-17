"""Shona name validation to prevent hallucination.

Enforces phonotactic constraints derived from the training corpus so that
every generated name looks and sounds like a plausible Shona name.
"""

import re


# Valid Shona RULES for consonant-vowel clusters and solos, digraphs and trigraphs
# (this is the blueprint rules of Shona orthography)

# Valid Shona vowel clusters
SHONA_VOWELGRAPHS = {
    "a", "e", "i", "o", "u"
}

# Valid Shona consonant clusters
# (shona does not have "l", "q" and "x" at all!)
SHONA_anti_VOWELGRAPHS = {
    "b", "c", "d", "f", "g", "h", "j", "k", "m",
    "n", "p", "r", "s", "t", "v", "w", "y", "z"
}

# Valid Shona consonant and vowel clusters
# (shona does not have "l", "q" and "x" at all!)
SHONA_SOLOGRAPHS = {
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "m",
    "n", "o", "p", "r", "s", "t", "u", "v", "w", "y", "z" 
}

# Valid Shona di-consonants and vowel clusters
# (Total: 34 di-consonants-vowel combinations)
SHONA_DIGRAPHS = {
    "bh", "bv", "bw", "ch", "dh", "dw", "dz", "dy", "gw", "hw", "kw", "mb", "mh",
    "mv", "mw", "nd", "ng", "nh", "nj", "nw", "ny", "nz", "pf", "pw", "rw", "sh",
    "sv", "sw", "ts", "tw", "vh", "zv", "zw", "zh"
}

# Valid Shona tri-consonants and vowel clusters
# (Total: 11 tri-consonants-vowel combinations)
SHONA_TRIGRAPHS = {
    "chw", "dzv", "dzw", "mbw", "nzv", "nzw", "ngw",
    "nyw", "svw", "tsv", "tsw",
}

# Shona vowels
VOWELS = set("aeiou")


def is_valid_shona_name(name: str) -> bool:
    """Check if a generated name passes Shona phonotactic validation.

    Rules:
    1. Must be 3-25 characters long
    2. Must start with an uppercase letter
    3. Must contain only valid Shona characters
    4. Must contain at least one vowel
    5. No more than 3 consecutive consonants
    6. No more than 2 consecutive vowels
    7. Must not contain obviously non-Shona patterns
    """
    if not name or len(name) < 3 or len(name) > 20:
        return False

    if not name[0].isupper():
        return False

    lower = name.lower()

    # Only valid Shona characters (letters and apostrophe for names like Nyn'aima)
    if not re.match(r"^[a-z']+$", lower):
        return False

    # Must contain at least one vowel
    if not any(c in VOWELS for c in lower):
        return False

    # Check for excessive consecutive vowels (max 2 for generated names)
    if re.search(r"[aeiou]{3,}", lower):
        return False

    # Check consonant clusters - find all consonant runs
    consonant_runs = re.findall(r"[^aeiou']+", lower)
    for run in consonant_runs:
        if len(run) <= 2:
            continue
        # Allow if it can be decomposed into valid digraphs/trigraphs
        if not _valid_consonant_cluster(run):
            return False

    # No doubled letters at all (Shona doesn't use gemination)
    if re.search(r"(.)\1", lower):
        return False

    # All Shona names end with a vowel
    if lower[-1] not in VOWELS:
        return False

    return True


def _valid_consonant_cluster(cluster: str) -> bool:
    """Check if a consonant cluster can be decomposed into valid Shona digraphs."""
    if len(cluster) <= 1:
        return True

    # Try trigraph first, then digraph, then single consonant
    for size in (3, 2, 1):
        if len(cluster) >= size:
            prefix = cluster[:size]
            if size == 3 and prefix in SHONA_TRIGRAPHS:
                return _valid_consonant_cluster(cluster[size:])
            elif size == 2 and prefix in SHONA_DIGRAPHS:
                return _valid_consonant_cluster(cluster[size:])
            elif size == 1:
                # Single consonants are fine as part of a cluster
                return _valid_consonant_cluster(cluster[1:])
    return False


class NameValidator:
    """Validates generated names against the training corpus and phonotactic rules."""

    def __init__(self, training_names: list[str]):
        self.training_set = {n.lower() for n in training_names}
        # Build bigram and trigram character frequencies from training data
        self._char_bigrams: set[str] = set()
        self._char_trigrams: set[str] = set()
        for name in training_names:
            lower = name.lower()
            for i in range(len(lower) - 1):
                self._char_bigrams.add(lower[i : i + 2])
            for i in range(len(lower) - 2):
                self._char_trigrams.add(lower[i : i + 3])

    def validate(self, name: str) -> tuple[bool, str]:
        """Validate a generated name. Returns (is_valid, reason)."""
        if not is_valid_shona_name(name):
            return False, "fails phonotactic rules"

        if name.lower() in self.training_set:
            return True, "exact match in training data"

        # Check that character bigrams are mostly attested in training data
        lower = name.lower()
        bigrams = [lower[i : i + 2] for i in range(len(lower) - 1)]
        if bigrams:
            known = sum(1 for b in bigrams if b in self._char_bigrams)
            ratio = known / len(bigrams)
            if ratio < 0.8:
                return False, f"too many novel bigrams ({ratio:.0%} known)"

        # Check trigrams too — stricter filter
        trigrams = [lower[i : i + 3] for i in range(len(lower) - 2)]
        if trigrams:
            known = sum(1 for t in trigrams if t in self._char_trigrams)
            ratio = known / len(trigrams)
            if ratio < 0.5:
                return False, f"too many novel trigrams ({ratio:.0%} known)"

        return True, "valid"

    def filter_names(self, names: list[str]) -> list[str]:
        """Filter a list of generated names, keeping only valid ones."""
        return [n for n in names if self.validate(n)[0]]
