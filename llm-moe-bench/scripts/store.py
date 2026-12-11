#!/usr/bin/env python3
"""Gzip storage for the data/ folders: JSON Lines and CSV as .gz, text logs as CSV rows.

usage: python3 scripts/store.py data/<run> ...   (run from llm-moe-bench; also data/ itself)
Each raw file is gzipped beside itself, read back and compared with the source, and only then deleted.
A .jsonl or .csv becomes .gz; a .txt log becomes .csv.gz with source,text rows, the source being the text before
the first colon; a .json document becomes one line of .jsonl.gz.
"""
import csv, gzip, io, json, sys
from pathlib import Path

SUFFIXES = (".jsonl", ".csv", ".txt", ".json")


def gz_read(path):
    return gzip.decompress(Path(path).read_bytes())


def gz_write(path, data):
    with gzip.GzipFile(filename=str(path), mode="wb", compresslevel=9, mtime=0) as f:
        f.write(data)


def read_jsonl(path):
    return [json.loads(line) for line in gz_read(path).decode("utf-8").splitlines() if line.strip()]


def write_jsonl(path, records):
    gz_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))


def convert(src):
    src = Path(src)
    if src.suffix in (".jsonl", ".csv"):
        data = src.read_bytes()
        dst = src.with_name(src.name + ".gz")
        gz_write(dst, data)
        ok = gz_read(dst) == data
    elif src.suffix == ".txt":
        text = src.read_bytes().decode("utf-8")
        lines = text.split("\n")
        trailing = text.endswith("\n")
        if trailing:
            lines.pop()
        rows = [line.split(":", 1) for line in lines]
        if any(len(row) != 2 for row in rows):
            raise SystemExit(f"{src}: a line has no 'source:' prefix, so it cannot be a source,text row")
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator="\n").writerows([["source", "text"], *rows])
        dst = src.with_suffix(".csv.gz")
        gz_write(dst, out.getvalue().encode("utf-8"))
        back = list(csv.reader(io.StringIO(gz_read(dst).decode("utf-8"), newline="")))[1:]
        ok = "\n".join(f"{s}:{t}" for s, t in back) + ("\n" if trailing else "") == text
    else:
        doc = json.loads(src.read_bytes().decode("utf-8"))
        dst = src.with_suffix(".jsonl.gz")
        write_jsonl(dst, [doc])
        ok = read_jsonl(dst) == [doc]
    if not ok:
        dst.unlink()
        raise SystemExit(f"{src}: the gzip file does not read back as the source; source kept")
    src.unlink()
    return dst


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        for src in sorted(Path(folder).iterdir()):
            if src.is_file() and src.suffix in SUFFIXES:
                print(convert(src).name)
