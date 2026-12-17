"""Character-level tokenizer with BOS/EOS tokens."""


class CharTokenizer:
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    PAD_TOKEN = "<PAD>"

    def __init__(self):
        self.char_to_id: dict[str, int] = {}
        self.id_to_char: dict[int, str] = {}
        self.vocab_size: int = 0
        self.bos_id: int = 0
        self.eos_id: int = 0
        self.pad_id: int = 0

    def build_from_names(self, names: list[str]) -> None:
        """Build vocabulary from list of names."""
        chars = sorted(set("".join(names)))
        # Reserve special tokens at the start
        special = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2

        self.char_to_id = {}
        self.id_to_char = {}
        for i, tok in enumerate(special):
            self.char_to_id[tok] = i
            self.id_to_char[i] = tok

        for i, ch in enumerate(chars, start=len(special)):
            self.char_to_id[ch] = i
            self.id_to_char[i] = ch

        self.vocab_size = len(self.char_to_id)

    def encode(self, name: str) -> list[int]:
        """Encode name to token ids with BOS/EOS."""
        return [self.bos_id] + [self.char_to_id[ch] for ch in name] + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back to string, stripping special tokens."""
        chars = []
        for i in ids:
            tok = self.id_to_char.get(i, "")
            if tok in (self.BOS_TOKEN, self.EOS_TOKEN, self.PAD_TOKEN):
                continue
            chars.append(tok)
        return "".join(chars)

    def get_valid_char_ids(self) -> set[int]:
        """Return set of token ids that correspond to actual characters (not special tokens)."""
        return {i for i in self.id_to_char if i not in (self.pad_id, self.bos_id, self.eos_id)}

    def save(self, path: str) -> None:
        """Save vocabulary to file."""
        with open(path, "w", encoding="utf-8") as f:
            for idx in sorted(self.id_to_char):
                tok = self.id_to_char[idx]
                f.write(f"{idx}\t{tok}\n")

    def load(self, path: str) -> None:
        """Load vocabulary from file."""
        self.char_to_id = {}
        self.id_to_char = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                idx_str, tok = line.rstrip("\n").split("\t", 1)
                idx = int(idx_str)
                self.char_to_id[tok] = idx
                self.id_to_char[idx] = tok
        self.vocab_size = len(self.char_to_id)
        self.pad_id = self.char_to_id[self.PAD_TOKEN]
        self.bos_id = self.char_to_id[self.BOS_TOKEN]
        self.eos_id = self.char_to_id[self.EOS_TOKEN]
