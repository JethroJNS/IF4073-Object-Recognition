# Tabel perbandingan klasik vs YOLO pada test set (dari metrics.json yang sudah ada)
# uv run python -m scripts.compare_methods

from __future__ import annotations

import json
import platform

from objrec.common.paths import resolve

SOURCES = [
    ("Gunting-Batu-Kertas", "Klasik", "results/classic/rps/metrics.json"),
    ("Gunting-Batu-Kertas", "YOLO", "results/yolo_rps/metrics.json"),
    ("Kartu Remi (52 kelas)", "Klasik", "results/classic_cards/metrics.json"),
    ("Kartu Remi (52 kelas)", "YOLO", "results/yolo_cards/metrics.json"),
]


def row(problem: str, method: str, path: str) -> dict:
    data = json.loads(resolve(path).read_text(encoding="utf-8"))
    if "mean_time_ms" in data:
        time_ms = data["mean_time_ms"]
        failed = sum(r[-1] for r in data["confusion"])
        n = data["n"]
    else:
        time_ms = data["time_ms"]["mean"]
        failed = data["n_failed"]
        n = data["n_images"]
    return {"masalah": problem, "metode": method, "n_test": n, "accuracy": round(data["accuracy"], 4),
            "macro_f1": round(data["macro_f1"], 4), "waktu_ms": round(time_ms, 1), "gagal": failed,
            "sumber": path}


def main() -> None:
    rows = [row(*s) for s in SOURCES]
    out = resolve("results/comparison")
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(
        {"rows": rows, "perangkat_rps": platform.platform(),
         "catatan": "Waktu klasik dan YOLO hanya dibandingkan dalam satu masalah. RPS diukur di perangkat ini, "
                    "kartu diukur di perangkat lain (Windows, CPU)."}, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| Masalah | Metode | N test | Accuracy | Macro F1 | Waktu (ms/citra) | Gagal |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['masalah']} | {r['metode']} | {r['n_test']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} "
                     f"| {r['waktu_ms']} | {r['gagal']} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
