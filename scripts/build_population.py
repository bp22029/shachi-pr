"""合成人口データに個性（BFI-2）を結合して、1枚の CSV にする。

個性データ側に含まれない世帯座標・世帯 ID などを、元の合成人口データから
``person_id`` で突き合わせて結合する。近隣を世帯座標の距離で定義し、世帯単位で
抽出するために必要な前処理である。

    python scripts/build_population.py

既定の入出力は data/ の下。結合は内部結合ではなく**完全一致を要求**する。
片側にしかない person_id があれば、黙って落とさずエラーにする。母集団の
取りこぼしは実験の妥当性に直結するため。

出力は gitignore 対象。人口データはコミットしない。
"""

import argparse
import csv
import sys
from pathlib import Path

# 元データが持つ列。この順序で出力の前半を作る。
BASE_COLUMNS = [
    "prefecture_code",
    "prefecture_name",
    "city_code",
    "city_name",
    "town_code",
    "town_name",
    "latitude",
    "longitude",
    "household_id",
    "family_type_id",
    "family_type",
    "num_member",
    "abnormal_household",
    "person_id",
    "age",
    "gender_id",
    "gender",
    "role_household_type_id",
    "role_household_type",
    "industry_type_id",
    "industry_type",
    "employment_type_id",
    "employment_type",
    "company_size_id",
    "company_size",
    "total_income",
]

# BFI-2 の5因子と各3ファセット。抜粋側から持ってくる。
PERSONALITY_COLUMNS = [
    "extraversion",
    "sociability",
    "assertiveness",
    "energy_level",
    "agreeableness",
    "compassion",
    "respectfulness",
    "trust",
    "conscientiousness",
    "organization",
    "productivity",
    "responsibility",
    "neuroticism",
    "anxiety",
    "depression",
    "emotional_volatility",
    "openness",
    "intellectual_curiosity",
    "aesthetic_sensitivity",
    "creative_imagination",
]


def read_keyed(path: Path, key: str) -> dict[str, dict[str, str]]:
    """CSV を person_id 引きの辞書にする。重複キーは黙って上書きせずエラーにする。"""
    rows: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            person_id = (row.get(key) or "").strip()
            if not person_id:
                raise SystemExit(f"{path}: {key} が空の行がある")
            if person_id in rows:
                raise SystemExit(f"{path}: {key}={person_id} が重複している")
            rows[person_id] = row
    if not rows:
        raise SystemExit(f"{path}: 行がない")
    return rows


def require_columns(path: Path, row: dict[str, str], expected: list[str]) -> None:
    missing = [column for column in expected if column not in row]
    if missing:
        raise SystemExit(f"{path}: 列が足りない: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/2015_001_8+_47356.csv"))
    parser.add_argument("--personality", type=Path, default=Path("data/Synthetic_Population_bfi2.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_population_with_bfi2.csv"))
    args = parser.parse_args()

    base = read_keyed(args.base, "person_id")
    personality = read_keyed(args.personality, "person_id")
    require_columns(args.base, next(iter(base.values())), BASE_COLUMNS)
    require_columns(args.personality, next(iter(personality.values())), PERSONALITY_COLUMNS)

    only_base = sorted(set(base) - set(personality))
    only_personality = sorted(set(personality) - set(base))
    print(f"元データ      : {len(base)} 人")
    print(f"個性データ    : {len(personality)} 人")
    if only_base or only_personality:
        print(f"元データのみ  : {len(only_base)} 人 {only_base[:5]}")
        print(f"個性データのみ: {len(only_personality)} 人 {only_personality[:5]}")
        raise SystemExit("person_id が完全一致しない。取りこぼしを黙って作らないため中断する")

    header = BASE_COLUMNS + PERSONALITY_COLUMNS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for person_id, row in base.items():
            writer.writerow(
                [row[column] for column in BASE_COLUMNS]
                + [personality[person_id][column] for column in PERSONALITY_COLUMNS]
            )

    households = {row["household_id"] for row in base.values()}
    with_coords = sum(1 for row in base.values() if row["latitude"] and row["longitude"])
    print(f"書き出し      : {args.out}  {len(base)} 人 / {len(header)} 列")
    print(f"世帯数        : {len(households)}")
    print(f"座標あり      : {with_coords} 人")
    if with_coords != len(base):
        print("警告: 座標のない人がいる。近隣の定義に影響する", file=sys.stderr)


if __name__ == "__main__":
    main()
