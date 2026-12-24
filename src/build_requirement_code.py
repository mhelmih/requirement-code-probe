"""Periksa setiap aturan di rules.toml, lalu buat dataset kebutuhan-kode.

Pemeriksaan label: jalankan kode A dan kode B pada semua cases.
- Kode A harus memenuhi semua hasil "a", dan kode B semua hasil "b".
- Kode A harus melanggar minimal satu hasil "b", dan sebaliknya.
  Tanpa syarat ini, pasangan "tidak cocok" bisa saja sebenarnya cocok.
"""

import ast
import copy
import csv
import sys
import tomllib
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent.parent / "data" / "requirement_code"
FIELDS = ["id", "requirement_a", "requirement_b", "code_a", "code_b", "cases"]


# Penutup yang sama membuat token terakhir selalu sama di semua contoh. Aktivasi
# diambil dari token itu, jadi perbedaannya hanya berasal dari teks sebelumnya.
ENDING = "# End of code."


def signature(code):
    """Nama fungsi dan parameternya. Harus sama di kode A dan kode B."""
    body = ast.parse(code).body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise ValueError("kode harus berisi tepat satu fungsi")
    return body[0].name, ast.unparse(body[0].args)


def run(code, args):
    namespace = {}
    exec(code, namespace)  # Aman hanya karena kita sendiri yang menulis rules.toml.
    return namespace[signature(code)[0]](*copy.deepcopy(args))


def check(rule):
    """Kembalikan daftar masalah. Daftar kosong berarti aturan ini valid."""
    missing = [field for field in FIELDS if not rule.get(field)]
    if missing:
        return [f"belum diisi: {', '.join(missing)}"]

    problems = []
    if rule["requirement_a"].strip() == rule["requirement_b"].strip():
        problems.append("kebutuhan A dan B sama")
    if len(rule["cases"]) < 3:
        problems.append("cases minimal 3, termasuk nilai batas")
    try:
        if signature(rule["code_a"]) != signature(rule["code_b"]):
            problems.append("nama fungsi atau parameter kode A dan B berbeda")
        for own, other in [("a", "b"), ("b", "a")]:
            results = [(case, run(rule[f"code_{own}"], case["args"])) for case in rule["cases"]]
            for case, result in results:
                if result != case[own]:
                    problems.append(
                        f"kode {own.upper()} dengan input {case['args']} menghasilkan "
                        f"{result!r}, seharusnya {case[own]!r}"
                    )
            if all(result == case[other] for case, result in results):
                problems.append(f"kode {own.upper()} juga memenuhi kebutuhan {other.upper()}")
    except Exception as error:
        problems.append(f"kode gagal berjalan: {type(error).__name__}: {error}")
    return problems


def build(rule):
    for requirement in "ab":
        for code in "ab":
            yield {
                "statement": f"# Requirement: {rule[f'requirement_{requirement}'].strip()}\n"
                f"{rule[f'code_{code}'].strip()}\n{ENDING}",
                "label": int(requirement == code),
                "rule_id": rule["id"],
                "requirement": requirement,
                "code": code,
            }


if __name__ == "__main__":
    rules = tomllib.loads((DATA / "rules.toml").read_text())["rule"]
    problems = {rule.get("id", f"aturan ke-{i}"): check(rule) for i, rule in enumerate(rules, 1)}
    for rule_id, count in Counter(rule.get("id") for rule in rules).items():
        if count > 1:
            problems[rule_id].append("id dipakai lebih dari sekali")

    for rule_id, found in problems.items():
        print(f"{'SALAH' if found else 'OK   '} {rule_id}")
        for problem in found:
            print(f"      - {problem}")
    if any(problems.values()):
        sys.exit("\nDataset tidak dibuat. Perbaiki aturan yang salah dulu.")

    rows = [row for rule in rules for row in build(rule)]
    with open(DATA / "pairs.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rules)} aturan -> {len(rows)} contoh di {DATA.name}/pairs.csv")
