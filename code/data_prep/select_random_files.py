"""
select_random_files.py
==========================
Randomly selects a given number of filenames from a directory and writes
them all into a single cell in a CSV file (column 3, row 2 by default),
separated by a pipe character "|".

Usage:
    python select_random_files.py <directory> <csv_file> [--count N] [--column N] [--row N] [--exclude LIST]

Arguments:
    directory   Path to the directory to sample files from.
    csv_file    Path to the CSV file to update (created if it doesn't exist).

Options:
    --count     Number of random files to select (default: 20).
    --column    Column number to write into, 1-based (default: 3).
    --row       Row number to write into, 1-based (default: 2).
    --sep       Separator between filenames inside the cell (default: "|").
    --exclude   Comma-separated list of filenames or numbers to exclude
                from the selection pool. A value is excluded if it matches
                a filename exactly OR appears anywhere inside a filename
                (e.g. "5" excludes "file_5.txt", "img5.png", etc.).

Behaviour:
    - All selected filenames are joined into a single string and placed
      in one cell at the specified row and column.
    - Files are sampled without replacement using random.sample.
    - If --exclude is given, matching files are removed from the pool
      BEFORE sampling, so they can never be picked.
    - If the CSV already exists, only the target cell is modified;
      all other cells are preserved.
    - If the CSV has fewer rows/columns than needed, empty ones are added.
    - If the directory contains fewer files than requested, all files are
      used and a warning is printed.

Examples:
    # 20 random files into column 3, row 2 (defaults)
    python select_random_files.py ./my_folder output.csv

    # 10 random files into column 4, row 3, separated by comma
    python select_random_files.py ./my_folder output.csv --count 10 --column 4 --row 3 --sep ","

    # Exclude specific numbers/files from the pool before selecting
    python select_random_files.py ./my_folder output.csv --exclude "3,7,12"
    python select_random_files.py ./my_folder output.csv --exclude "file_3.txt,file_7.txt"

Dependencies:
    Standard library only — os, random, csv, argparse.
"""

import os
import random
import csv
import argparse


def get_random_filenames(
    directory: str,
    count: int = 20,
    exclude: list[str] | None = None,
) -> list[str]:
    """Return up to `count` random filenames from the given directory.

    `exclude` is an optional list of strings/numbers. Any filename that
    exactly matches an exclude value, OR that contains it as a substring
    (e.g. "5" matching "file_5.txt"), is removed from the candidate pool
    before sampling.
    """
    try:
        files = [
            f for f in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, f))
        ]
    except FileNotFoundError:
        raise FileNotFoundError(f"Directory not found: {directory}")

    if exclude:
        exclude_set = set(exclude)
        before = len(files)
        files = [
            f for f in files
            if f not in exclude_set
            and not any(ex in f for ex in exclude_set)
        ]
        removed = before - len(files)
        if removed:
            print(f"Excluded {removed} file(s) matching: {', '.join(exclude)}")

    if len(files) < count:
        print(f"Warning: only {len(files)} files found; using all of them.")
        count = len(files)

    return random.sample(files, count)


def update_csv(csv_path: str, filenames: list[str], column_index: int = 2, row_index: int = 1, sep: str = "|") -> None:
    """
    Read the CSV, place all filenames joined by `sep` into a single cell
    at (row_index, column_index) (both 0-based), and write the result back.

    All other cells are left unchanged.
    """
    rows = []

    # Read existing CSV (if it exists)
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

    # Ensure enough rows exist
    while len(rows) <= row_index:
        rows.append([])

    # Ensure the target row has enough columns
    while len(rows[row_index]) <= column_index:
        rows[row_index].append("")

    # Write all filenames into the single target cell
    rows[row_index][column_index] = sep.join(filenames)

    # Write back
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(
        f"Updated '{csv_path}' — {len(filenames)} filename(s) written to "
        f"row {row_index + 1}, column {column_index + 1} as a single cell."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Pick random filenames from a directory and write them all into one CSV cell."
    )
    parser.add_argument("directory", help="Path to the directory to sample files from.")
    parser.add_argument("csv_file", help="Path to the CSV file to update (created if it doesn't exist).")
    parser.add_argument("--count", type=int, default=20, help="Number of random files to select (default: 20).")
    parser.add_argument("--column", type=int, default=3, help="Column number to write into, 1-based (default: 3).")
    parser.add_argument("--row", type=int, default=2, help="Row number to write into, 1-based (default: 2).")
    parser.add_argument("--sep", type=str, default="|", help='Separator between filenames in the cell (default: "|").')
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help='Comma-separated list of filenames or numbers to exclude from selection '
             '(e.g. "3,7,12" or "file_3.txt,file_7.txt"). Matches exact filenames or substrings.',
    )
    args = parser.parse_args()

    column_index = args.column - 1  # convert to 0-based
    row_index = args.row - 1        # convert to 0-based

    exclude_list = [x.strip() for x in args.exclude.split(",") if x.strip()] if args.exclude else []

    filenames = get_random_filenames(args.directory, args.count, exclude_list)
    print(f"Selected {len(filenames)} file(s):")
    for name in filenames:
        print(f"  {name}")

    update_csv(args.csv_file, filenames, column_index, row_index, args.sep)


if __name__ == "__main__":
    main()