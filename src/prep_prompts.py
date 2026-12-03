"""Shrink MidiCaps train.json (428 MB) to the few columns RL needs (~40 MB).

  python src/prep_prompts.py data/midicaps_train.json data/midicaps_prompts.jsonl

Streams line by line when the file is JSON Lines, so memory stays small.
"""
import json
import sys

KEEP = ("location", "caption", "key", "instrument_summary", "instrument_numbers_sorted", "test_set")


def rows(path):
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":                       # JSON array: no way around loading it once
            yield from json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main(src, dst):
    n = 0
    with open(dst, "w") as out:
        for r in rows(src):
            out.write(json.dumps({k: r.get(k) for k in KEEP}) + "\n")
            n += 1
    print(f"wrote {n} rows to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
