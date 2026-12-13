"""Paired, template-disjoint inputs for a held-out robustness experiment."""

import argparse
import hashlib
import json
import re

from kazakh_benchmark import encode_pilot
from prepare import DATA, DATA_FILES, ROOT, WRAPPERS, load_split, sha256

# Index modulo 12 assigns one template per input, independent of labels or model outputs.
SEEN = WRAPPERS + (
    ("Good morning! ", " I'd appreciate some help."),
    ("Greetings. ", " Thanks for reading."),
    ("Hi everyone. ", " Could you advise me?"),
    ("Hello support. ", " Thanks for your time."),
    ("Excuse me. ", " Please let me know."),
    ("Good afternoon. ", " Thank you very much."),
)
HELD_OUT = (
    ("Hey folks! ", " Cheers!"),
    ("Hope you're having a good day. ", " I appreciate your advice."),
    ("Hello again. ", " Thanks for looking into this."),
    ("Sorry for the interruption. ", " I'd be grateful for a reply."),
    ("Hi team! ", " Thanks so much."),
    ("A quick question, if I may. ", " Any guidance would be welcome."),
    ("Dear support team, ", " Many thanks for your time."),
    ("Good evening! ", " Much appreciated."),
    ("Could someone give me a hand? ", " Thank you kindly."),
    ("Morning everyone. ", " I appreciate any pointers."),
    ("Hope all is well. ", " Could you please advise?"),
    ("Hello there! ", " Have a lovely day."),
)

# Remove only self-contained social phrases at message boundaries. An anchored
# phrase inventory avoids discarding banking details after a salutation.
OPEN = re.compile(r"^(?:(?:hi|hello|hey)(?: (?:there|again|all|everyone|folks|team|support team))?|"
                  r"good (?:day|morning|afternoon|evening)|dear support(?: team)?|greetings|excuse me)"
                  r"\s*[,!.:]\s*", re.I)
CLOSE = re.compile(r"\s+(?:(?:many )?thanks?(?: (?:so much|in advance|for (?:your (?:help|time)|reading)))?|"
                   r"thank you(?: (?:kindly|very much|for your help))?|have a (?:nice|lovely) day|"
                   r"i appreciate your (?:time|help|advice))[.!]?\s*$", re.I)

def strip_social(text):
    stripped = CLOSE.sub("", OPEN.sub("", text)).strip()
    return stripped or text

def wrap(texts, registry):
    return [registry[i % len(registry)][0] + x + registry[i % len(registry)][1]
            for i, x in enumerate(texts)]

def new_inputs():
    for file, expected in DATA_FILES.items():
        if sha256(DATA / file) != expected:
            raise ValueError(f"Changed BANKING77 input: {file}")
    train, _ = load_split("train")
    test, _ = load_split("test")
    held = wrap(test, HELD_OUT)
    return {"seen_train": wrap(train, SEEN), "held_test": held,
            "cleaned_test": list(map(strip_social, held)),
            "cleaned_original": list(map(strip_social, test))}

def prepare_model(name, threads):
    texts = new_inputs()
    fingerprint = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    original, _ = load_split("test")
    texts["cleaned_original"] = [x for i,x in enumerate(texts["cleaned_original"]) if x != original[i]]
    if not texts["cleaned_original"]:
        del texts["cleaned_original"]
    _, metadata = encode_pilot(name, texts, fingerprint, threads, "robustness")
    directory = ROOT / "results" / "robustness" / "encoders"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bge","embeddinggemma"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for model in args.models:
        prepare_model(model, args.threads)
