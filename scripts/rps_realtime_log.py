# Rekam uji real-time YOLO RPS (webcam atau berkas video): log per frame, ringkasan, dan snapshot
# uv run python -m scripts.rps_realtime_log --source 0 --name terang-jarak-dekat --show

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from time import perf_counter

import cv2
import numpy as np

from object_recognition.common.draw import draw_boxes
from object_recognition.yolo.detector import YoloDetector
from objrec.common.paths import resolve
from scripts.tune_rps_yolo import INFER_JSON, WEIGHTS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="0", help="indeks webcam (mis. 0) atau path berkas video")
    ap.add_argument("--name", required=True, help="nama kondisi uji, mis. terang-jarak-dekat")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--save-every", type=int, default=60)
    ap.add_argument("--show", action="store_true", help="tampilkan jendela (tekan q untuk berhenti)")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else str(resolve(args.source))
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Sumber tidak bisa dibuka: {args.source}")

    params = json.loads(INFER_JSON.read_text(encoding="utf-8"))
    detector = YoloDetector(WEIGHTS, conf=params["conf"], iou=params["iou"])
    out = resolve("results/realtime/rps") / args.name
    (out / "frames").mkdir(parents=True, exist_ok=True)

    rows, labels, latencies = [], Counter(), []
    frames_with_object = 0
    start = perf_counter()
    last = start
    for index in range(args.max_frames):
        ok, frame = capture.read()
        if not ok:
            break
        result = detector.predict(frame)
        now = perf_counter()
        fps = 1 / max(now - last, 1e-6)
        last = now
        latencies.append(result.time_ms)
        labels[result.label or "FAIL"] += 1
        frames_with_object += bool(result.boxes)
        rows.append([index, f"{result.time_ms:.2f}", f"{fps:.2f}", len(result.boxes), result.label or "",
                     "" if result.confidence is None else f"{result.confidence:.4f}"])
        annotated = draw_boxes(frame, result.boxes)
        if index % args.save_every == 0:
            cv2.imwrite(str(out / "frames" / f"frame_{index:05d}_{result.label}.jpg"), annotated)
        if args.show:
            cv2.imshow("RPS real-time", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    capture.release()
    cv2.destroyAllWindows()

    elapsed = perf_counter() - start
    lat = np.array(latencies)
    summary = {
        "name": args.name,
        "source": str(args.source),
        "frames": len(rows),
        "avg_fps": len(rows) / elapsed if elapsed else 0.0,
        "inference_ms": {"mean": float(lat.mean()), "p95": float(np.percentile(lat, 95))} if len(lat) else {},
        "frames_with_detection": frames_with_object,
        "label_counts": dict(labels),
        "inference_params": params,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_ms", "fps", "n_detections", "label", "confidence"])
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "inference_params"}, indent=2))
    print(f"Hasil: {out}")


if __name__ == "__main__":
    main()
