import pandas as pd
from pathlib import Path

ESSAY_ID = "10535"
HELDOUT_PROMPT = 2

original_path = Path("asap_train_with_all_traits.tsv")
paes_path = Path(f"PAES-data/{HELDOUT_PROMPT}/train.tsv")


def norm_id(value):
    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value).strip()


def check_file(path, encoding="utf-8"):
    print(f"\n{'=' * 60}")
    print("File:", path.resolve())

    if not path.exists():
        print("ERROR: File not found")
        return

    df = pd.read_csv(
        path,
        sep="\t",
        encoding=encoding,
        low_memory=False
    )

    print("Total rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Essay ID dtype:", df["essay_id"].dtype)

    ids = df["essay_id"].map(norm_id)
    matches = df[ids == ESSAY_ID]

    print("Matching rows:", len(matches))

    if not matches.empty:
        cols = ["essay_id", "essay_set"]

        if "organization" in df.columns:
            cols.append("organization")

        print(matches[cols].to_string(index=False))

        for value in matches["essay_id"]:
            print("Raw ID:", repr(value))
            print("Raw type:", type(value))
            print("Normalized ID:", repr(norm_id(value)))

    original = df.set_index(ids, drop=False)

    print("ID exists in normalized index:",
          ESSAY_ID in original.index)

    if "organization" in df.columns:
        eligible = df[
            pd.to_numeric(
                df["organization"], errors="coerce"
            ).notna() & df["essay"].notna()
        ]

        print("ID exists after trait filtering:",
              ESSAY_ID in set(eligible["essay_id"].map(norm_id)))


check_file(original_path)

try:
    check_file(paes_path)
except UnicodeDecodeError:
    check_file(paes_path, encoding="latin-1")