"""Evaluasi 4 skenario YOLO11n/CBAM dengan/tanpa tiling.

Instal: pip install ultralytics opencv-python numpy
Jalankan: python evaluasi_yolo11_cbam_tiling_revisi.py

Catatan: metrik manual untuk semua skenario; validasi Ultralytics untuk
skenario TANPA tiling. Perbedaan dilaporkan, tidak disembunyikan.
"""
from __future__ import annotations
import csv
import json
import platform
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
import ultralytics
from ultralytics.utils import nms as _ul_nms

# Samakan pascaproses dengan model.val(): Ultralytics val memakai multi_label=True.
# Tanpa ini, model.predict() hanya memberi 1 kelas per kotak, sehingga mAP manual lebih rendah.
_nms_asli = _ul_nms.non_max_suppression
def _nms_multi_label(*args, **kwargs):
    kwargs["multi_label"] = True
    return _nms_asli(*args, **kwargs)
_ul_nms.non_max_suppression = _nms_multi_label

# ===================== UBAH PATH DI SINI =====================
MODELS = {
    "baseline": r"C:\Users\Asus\Downloads\Material\Yolov11n_baseline_best.pt",
    "cbam": r"C:\Users\Asus\Downloads\Material\CBAM_best.pt",
}
TEST_IMAGES = r"C:\Users\Asus\Downloads\Material\dataset_final\images\test"
TEST_LABELS = r"C:\Users\Asus\Downloads\Material\dataset_final\labels\test"
DATA_YAML = r"C:\Users\Asus\Downloads\Material\dataset_final\data.yaml"
OUTPUT_DIR = "hasil_evaluasi_final2"
NAMA_KELAS = ["hole", "knot", "stain"]  # cek terhadap data.yaml

IMGSZ, CONF_AP, CONF_OP = 640, 0.001, 0.25
NMS_IOU, MAX_DET = 0.7, 300
TILE, OVERLAP, MERGE_IOU = 640, 0.20, 0.50
MERGE_METRIC = "iou"  # "iou" atau "ios"
IOU_MATCH = 0.50
N_BOOT, SEED = 0, 42
INTERAKTIF = False  # True: satu gambar -> ENTER -> gambar berikutnya
SAVE_PREVIEW = "all"  # all | errors | none
SKENARIO_AKTIF = None  # misalnya ["baseline_notile", "cbam_notile"]
VALIDASI_ULTRALYTICS = False  # hanya skenario non-tiling dan jika DATA_YAML ada
IZINKAN_LABEL_HILANG_SEBAGAI_NEGATIF = False  # default: ERROR jika label tidak ada
TOLERANSI_MAP = 0.02  # beda absolut mAP yang memunculkan peringatan
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRS = np.linspace(.5, .95, 10)
AP_LABELS = [f"AP{int(round(t * 100)):02d}" for t in THRS]
NC = len(NAMA_KELAS)


def save_csv(path, rows, headers):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            extrasaction="ignore"
        )

        writer.writeheader()

        for row in rows:
            row_baru = {}

            for key, value in row.items():
                if isinstance(value, (float, np.floating)):
                    row_baru[key] = f"{value:.4f}"
                else:
                    row_baru[key] = value

            writer.writerow(row_baru)

def box_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(rb - lt, 0), axis=2)
    aa = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0), axis=1)
    bb = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0), axis=1)
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def nms(boxes, scores, threshold, metric):
    order = np.argsort(-scores, kind="stable")
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.maximum(rb - lt, 0), axis=1)
        denominator = np.minimum(area[i], area[rest]) if metric == "ios" else area[i] + area[rest] - inter
        order = rest[inter / np.maximum(denominator, 1e-9) <= threshold]
    return np.asarray(keep, dtype=int)


def tile_coords(w, h):
    stride = max(1, int(TILE * (1 - OVERLAP)))
    def starts(length):
        if length <= TILE:
            return [0]
        values = list(range(0, length - TILE + 1, stride))
        if values[-1] != length - TILE:
            values.append(length - TILE)
        return values
    return [(x, y, min(x + TILE, w), min(y + TILE, h)) for y in starts(h) for x in starts(w)]


def predict(model, image):
    result = model.predict(image, imgsz=IMGSZ, conf=CONF_AP, iou=NMS_IOU,
                           max_det=MAX_DET, verbose=False)[0]
    b = result.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4)
    s = result.boxes.conf.cpu().numpy().astype(float)
    c = result.boxes.cls.cpu().numpy().astype(int)
    return b, s, c


def predict_tiled(model, image):
    h, w = image.shape[:2]
    
    coords = tile_coords(w, h)
    if len(coords) == 1:
        return predict(model, image)
    
    all_b, all_s, all_c = [], [], []
    
    for x1, y1, x2, y2 in coords:
        b, s, c = predict(model, image[y1:y2, x1:x2])
        if len(b):
            b += np.array([x1, y1, x1, y1])
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
            all_b.append(b)
            all_s.append(s)
            all_c.append(c)
    if not all_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    b, s, c = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
    keep = []
    for k in np.unique(c):
        ix = np.where(c == k)[0]
        keep.extend(ix[nms(b[ix], s[ix], MERGE_IOU, MERGE_METRIC)])
    keep = np.asarray(keep, dtype=int)
    keep = keep[np.argsort(-s[keep], kind="stable")][:MAX_DET]
    return b[keep], s[keep], c[keep]


def read_gt(path, w, h):
    if not path.exists():
        if IZINKAN_LABEL_HILANG_SEBAGAI_NEGATIF:
            return np.zeros((0, 5))
        raise FileNotFoundError(f"Label tidak ada: {path}. Jangan otomatis anggap gambar negatif.")
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            vals = [float(z) for z in line.split()]
        except ValueError as e:
            raise ValueError(f"Label tidak numerik {path}:{no}") from e
        if len(vals) != 5 and (len(vals) < 7 or len(vals) % 2 == 0):
            raise ValueError(f"Format label keliru {path}:{no}")
        kf = vals[0]
        if not kf.is_integer() or not (0 <= int(kf) < NC):
            raise ValueError(f"ID kelas tidak valid {path}:{no}: {kf}")
        if not all(np.isfinite(vals)) or any(v < 0 or v > 1 for v in vals[1:]):
            raise ValueError(f"Koordinat di luar [0,1] {path}:{no}")
        if len(vals) == 5:
            xc, yc, bw, bh = vals[1:]
            if bw <= 0 or bh <= 0:
                raise ValueError(f"Ukuran kotak nol {path}:{no}")
            x1, y1, x2, y2 = xc - bw/2, yc - bh/2, xc + bw/2, yc + bh/2
        else:
            xs, ys = vals[1::2], vals[2::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"BBox tidak valid {path}:{no}")
        rows.append([int(kf), max(0, x1)*w, max(0, y1)*h, min(1, x2)*w, min(1, y2)*h])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def validate_dataset(images, labels):
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Folder images/labels tidak ditemukan: {images} | {labels}")
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise ValueError("Folder test tidak berisi gambar")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Ada nama file gambar dengan stem sama (berbeda ekstensi)")
    missing, corrupt, gt_counts, negative = [], [], Counter(), 0
    for file in files:
        im = cv2.imread(str(file))
        if im is None:
            corrupt.append(str(file))
            continue
        lab = labels / (file.stem + ".txt")
        if not lab.exists():
            missing.append(str(lab))
        if lab.exists() or IZINKAN_LABEL_HILANG_SEBAGAI_NEGATIF:
            gt = read_gt(lab, im.shape[1], im.shape[0])
            negative += int(len(gt) == 0)
            gt_counts.update(gt[:, 0].astype(int).tolist())
    if corrupt:
        raise ValueError("Gambar tidak bisa dibaca: " + "; ".join(corrupt[:10]))
    if missing and not IZINKAN_LABEL_HILANG_SEBAGAI_NEGATIF:
        raise FileNotFoundError(f"{len(missing)} label hilang; contoh: " + "; ".join(missing[:10]))
    orphan = sorted(p.name for p in labels.glob("*.txt") if p.stem not in {f.stem for f in files})
    report = {"jumlah_gambar": len(files), "jumlah_gambar_negatif": negative,
              "jumlah_label_hilang": len(missing), "jumlah_label_tanpa_gambar": len(orphan),
              "contoh_label_tanpa_gambar": orphan[:20],
              "jumlah_gt_per_kelas": {NAMA_KELAS[k]: gt_counts[k] for k in range(NC)}}
    print("VALIDASI DATASET:", json.dumps(report, indent=2, ensure_ascii=False))
    return files, report


def match(gt, b, s, c, thresholds=THRS):
    """Matching greedy confidence descending, per gambar, kelas sama, per ambang IoU."""
    o = np.argsort(-s, kind="stable")
    b, s, c = b[o], s[o], c[o]
    tp = np.zeros((len(s), len(thresholds)), dtype=bool)
    if len(gt) and len(b):
        ious = box_iou(b, gt[:, 1:])
        for ti, threshold in enumerate(thresholds):
            used = set()
            for pi in range(len(b)):
                candidates = [j for j in range(len(gt)) if j not in used and
                              int(gt[j, 0]) == int(c[pi]) and ious[pi, j] >= threshold]
                if candidates:
                    j = max(candidates, key=lambda q: ious[pi, q])
                    used.add(j)
                    tp[pi, ti] = True
    return {"conf": s, "cls": c, "tp": tp, "gt_cls": gt[:, 0].astype(int)}


def compute_ap(rec, prec):
    if not len(rec):
        return 0.0
    # Interpolasi 101 titik, sama dengan ultralytics.utils.metrics.compute_ap.
    mrec = np.concatenate(([0.], rec, [rec[-1]], [1.]))
    mpre = np.concatenate(([1.], prec, [0.], [0.]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))



def metrics(items, conf_threshold=CONF_OP):
    ap = np.full((NC, len(THRS)), np.nan)
    records = []

    for k in range(NC):
        n_gt = sum(
            int(np.count_nonzero(z["gt_cls"] == k))
            for z in items
        )

        scores = np.concatenate([
            z["conf"][z["cls"] == k] for z in items
        ])

        tps = np.concatenate([
            z["tp"][z["cls"] == k] for z in items
        ], axis=0)

        order = np.argsort(-scores, kind="stable")
        scores, tps = scores[order], tps[order]

        if n_gt:
            ap[k, :] = 0

            if len(scores):
                for ti in range(len(THRS)):
                    ct = np.cumsum(tps[:, ti].astype(int))
                    cf = np.cumsum((~tps[:, ti]).astype(int))

                    ap[k, ti] = compute_ap(
                        ct / n_gt,
                        ct / np.maximum(ct + cf, 1)
                    )

        tp = fp = 0

        for z in items:
            selected = (
                (z["cls"] == k) &
                (z["conf"] >= conf_threshold)
            )

            tp += int(z["tp"][selected, 0].sum())
            fp += int(
                selected.sum() - z["tp"][selected, 0].sum()
            )

        fn = n_gt - tp

        p = tp / (tp + fp) if tp + fp else 0
        r = tp / n_gt if n_gt else 0
        f1 = 2 * p * r / (p + r) if p + r else 0

        record = {
            "kelas": NAMA_KELAS[k],
            "GT": n_gt,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision@0.25": p,
            "Recall@0.25": r,
            "F1@0.25": f1,
        }

        # Simpan AP pada setiap ambang IoU
        for ti, label in enumerate(AP_LABELS):
            record[label] = ap[k, ti]

        record["AP50-95"] = (
            float(np.nanmean(ap[k]))
            if n_gt else np.nan
        )

        records.append(record)

    valid = [a for a in records if a["GT"] > 0]

    m50 = (
        float(np.mean([a["AP50"] for a in valid]))
        if valid else float("nan")
    )

    m95 = (
        float(np.mean([a["AP50-95"] for a in valid]))
        if valid else float("nan")
    )

    summary = {
        "P_macro@0.25": np.mean(
            [a["Precision@0.25"] for a in valid]
        ) if valid else float("nan"),

        "R_macro@0.25": np.mean(
            [a["Recall@0.25"] for a in valid]
        ) if valid else float("nan"),

        "F1_macro@0.25": np.mean(
            [a["F1@0.25"] for a in valid]
        ) if valid else float("nan"),

        "mAP50": m50,
        "mAP50-95": m95,
    }

    # Simpan rata-rata AP seluruh kelas pada setiap IoU
    for label in AP_LABELS:
        values = [
            a[label] for a in valid
            if np.isfinite(a[label])
        ]

        summary[label] = (
            float(np.mean(values))
            if values else float("nan")
        )

    return records, summary


def detailed_errors(gt, b, s, c):
    selected = s >= CONF_OP
    b, s, c = b[selected], s[selected], c[selected]
    order = np.argsort(-s, kind="stable")
    b, s, c = b[order], s[order], c[order]
    ious = box_iou(b, gt[:, 1:])
    used, matched = set(), set()
    out = []
    for i in range(len(s)):
        candidates = [j for j in range(len(gt)) if j not in used and
                      int(gt[j, 0]) == int(c[i]) and ious[i, j] >= IOU_MATCH]
        if candidates:
            j = max(candidates, key=lambda q: ious[i, q])
            used.add(j)
            matched.add(i)
            out.append({"jenis": "TP", "kelas_gt": NAMA_KELAS[int(gt[j, 0])],
                        "kelas_pred": NAMA_KELAS[int(c[i])], "confidence": float(s[i]),
                        "IoU": float(ious[i, j]), "bbox": b[i].tolist()})
    for i in range(len(s)):
        if i in matched:
            continue
        overlapping = np.where(ious[i] >= IOU_MATCH)[0]
        same = [j for j in overlapping if int(gt[j, 0]) == int(c[i])]
        other = [j for j in overlapping if int(gt[j, 0]) != int(c[i])]
        j = max(same or other, key=lambda q: ious[i, q]) if len(same or other) else None
        kind = "FP_duplikat" if same else ("FP_salah_kelas" if other else "FP_latar")
        out.append({"jenis": kind, "kelas_gt": NAMA_KELAS[int(gt[j, 0])] if j is not None else "-",
                    "kelas_pred": NAMA_KELAS[int(c[i])], "confidence": float(s[i]),
                    "IoU": float(ious[i, j]) if j is not None else 0., "bbox": b[i].tolist()})
    for j in range(len(gt)):
        if j in used:
            continue
        candidates = np.where(ious[:, j] >= IOU_MATCH)[0]
        kind = "FN_salah_kelas" if len(candidates) and any(c[i] != int(gt[j,0]) for i in candidates) else "FN_tidak_terdeteksi"
        out.append({"jenis": kind, "kelas_gt": NAMA_KELAS[int(gt[j, 0])],
                    "kelas_pred": "-", "confidence": "", "IoU": float(ious[:, j].max()) if len(s) else 0.,
                    "bbox": gt[j, 1:].tolist()})
    return out


def preview(image, gt, details):
    canvas = image.copy()
    for k, x1, y1, x2, y2 in gt:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 180, 0), 2)
        cv2.putText(canvas, "GT " + NAMA_KELAS[int(k)], (int(x1), max(18, int(y1)-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0,180,0), 2)
    for d in details:
        box = d["bbox"]
        color = (255, 120, 0) if d["jenis"] == "TP" else (0,0,255) if d["jenis"].startswith("FP") else (0,200,255)
        x1,y1,x2,y2 = map(int, box)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 2)
        label = f'{d["jenis"]} {d["kelas_pred"] if d["jenis"] != "FN_tidak_terdeteksi" else d["kelas_gt"]}'
        cv2.putText(canvas, label[:42], (x1, max(18, y2+18)), cv2.FONT_HERSHEY_SIMPLEX, .50, color, 2)
    return canvas


def show_one(image, window_title):
    """Tampilkan gambar dan minta penilaian manual."""
    opened = False

    try:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.imshow(window_title, image)
        cv2.waitKey(100)
        opened = True
    except cv2.error:
        print("Gambar tidak bisa ditampilkan.")
        print("Gunakan file preview yang tersimpan.")

    try:
        while True:
            jawaban = input(
                "Penilaian manual [t=TRUE, f=FALSE, q=berhenti]: "
            ).strip().lower()

            if jawaban == "t":
                return "TRUE"

            if jawaban == "f":
                return "FALSE"

            if jawaban == "q":
                return None

            print("Masukkan t, f, atau q.")

    finally:
        if opened:
            cv2.destroyWindow(window_title)
            cv2.waitKey(1)

def validate_with_ultralytics(model, model_name, out):
    if not VALIDASI_ULTRALYTICS or not DATA_YAML:
        return None
    yaml = Path(DATA_YAML)
    if not yaml.is_file():
        raise FileNotFoundError(f"DATA_YAML tidak ditemukan: {yaml}")
    print(f"Validasi Ultralytics: {model_name}")
    res = model.val(data=str(yaml), split="test", imgsz=IMGSZ, conf=CONF_AP,
                    iou=NMS_IOU, max_det=MAX_DET, plots=False, verbose=False,
                    project=str((out / "ultralytics_val").resolve()), name=model_name, exist_ok=True)
    return {"mAP50_ultralytics": float(res.box.map50),
            "mAP50-95_ultralytics": float(res.box.map),
            "P_ultralytics": float(res.box.mp), "R_ultralytics": float(res.box.mr)}


def bootstrap(caches, summary_names, all_gt_classes):
    if N_BOOT <= 0 or len(summary_names) < 2:
        return [], 0
    length = len(caches[summary_names[0]])
    if any(len(caches[n]) != length for n in summary_names):
        raise ValueError("Bootstrap perlu jumlah gambar sama untuk semua skenario")
    if any([z["file"] for z in caches[n]] != [z["file"] for z in caches[summary_names[0]]] for n in summary_names):
        raise ValueError("Urutan nama file beda antar skenario")
    rng = np.random.default_rng(SEED)
    draws, skipped = {n: [] for n in summary_names}, 0
    for _ in range(N_BOOT):
        # Paired bootstrap; tolakan resample yang tidak memiliki seluruh kelas test asli.
        sample = None
        for attempt in range(200):
            indices = rng.integers(0, length, length)
            present = set(int(k) for i in indices for k in caches[summary_names[0]][i]["gt_cls"])
            if all_gt_classes.issubset(present):
                sample = indices
                break
        if sample is None:
            skipped += 1
            continue
        for n in summary_names:
            _, score = metrics([caches[n][i] for i in sample])
            draws[n].append((score["mAP50"], score["mAP50-95"]))
    rows = []
    for n in summary_names:
        ar = np.array(draws[n])
        if not len(ar):
            continue
        for j, metric in enumerate(("mAP50", "mAP50-95")):
            v = ar[:, j]
            rows.append({"perbandingan": n, "metrik": metric, "bootstrap_rata_rata": v.mean(),
                         "CI95_bawah": np.percentile(v,2.5), "CI95_atas": np.percentile(v,97.5),
                         "proporsi_selisih_positif": "", "n_valid": len(v)})
    pairs = [("cbam_notile","baseline_notile"), ("cbam_tile","baseline_tile"),
             ("baseline_tile","baseline_notile"), ("cbam_tile","cbam_notile")]
    for a,b in pairs:
        if a not in draws or b not in draws or not draws[a]:
            continue
        diff = np.array(draws[a]) - np.array(draws[b])
        for j, metric in enumerate(("mAP50", "mAP50-95")):
            v = diff[:,j]
            rows.append({"perbandingan": a+" - "+b, "metrik": metric,
                         "bootstrap_rata_rata": v.mean(), "CI95_bawah": np.percentile(v,2.5),
                         "CI95_atas": np.percentile(v,97.5),
                         "proporsi_selisih_positif": (v>0).mean(), "n_valid": len(v)})
    return rows, skipped


def main():
    if not 0 <= OVERLAP < 1 or MERGE_METRIC not in ("iou", "ios") or not 0 < CONF_AP <= CONF_OP:
        raise ValueError("Konfigurasi tiling/confidence tidak valid")
    random.seed(SEED)
    np.random.seed(SEED)
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    images, report = validate_dataset(Path(TEST_IMAGES), Path(TEST_LABELS))
    configuration = {"timestamp": datetime.now().isoformat(), "python": sys.version,
                     "platform": platform.platform(), "numpy": np.__version__,
                     "opencv": cv2.__version__, "ultralytics": ultralytics.__version__,
                     "models": MODELS, "test_images": TEST_IMAGES, "test_labels": TEST_LABELS,
                     "data_yaml": DATA_YAML, "class_names": NAMA_KELAS, "imgsz": IMGSZ,
                     "conf_ap": CONF_AP, "conf_operasi": CONF_OP, "nms_iou": NMS_IOU,
                     "max_det": MAX_DET, "tile": TILE, "overlap": OVERLAP,
                     "merge_iou": MERGE_IOU, "merge_metric": MERGE_METRIC,
                     "bootstrap": N_BOOT, "seed": SEED, "dataset_report": report,
                     "catatan": "AP manual tidak otomatis identik Ultralytics; tiling saat inferensi, bukan training."}
    (out / "konfigurasi_evaluasi.json").write_text(json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8")
    caches, summaries, val_rows = {}, [], []
    stopped = False
    for model_name, model_path in MODELS.items():
        if not any(SKENARIO_AKTIF is None or f"{model_name}_{x}" in SKENARIO_AKTIF for x in ("notile", "tile")):
            continue
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model tidak ada: {model_path}")
        model = YOLO(model_path)
        model_classes = [model.names.get(i, "") for i in range(NC)] if isinstance(model.names, dict) else list(model.names)
        if model_classes != NAMA_KELAS:
            raise ValueError(f"Urutan kelas model tidak sama: {model_classes} vs {NAMA_KELAS}")
        if VALIDASI_ULTRALYTICS and DATA_YAML:
            value = validate_with_ultralytics(model, model_name, out)
            val_rows.append({"model": model_name, **value})
        else:
            print("CATATAN: validasi model.val() dilewati. Isi DATA_YAML agar diaktifkan.")
        for tiled in (False, True):
            scenario = f"{model_name}_{'tile' if tiled else 'notile'}"
            if SKENARIO_AKTIF is not None and scenario not in SKENARIO_AKTIF:
                continue
            print("\n=====", scenario, "=====")
            folder = out / scenario
            folder.mkdir(parents=True, exist_ok=True)
            cache, image_rows, object_rows = [], [], []
            for idx, img_path in enumerate(images, 1):
                img = cv2.imread(str(img_path))
                h,w = img.shape[:2]
                gt = read_gt(Path(TEST_LABELS) / (img_path.stem + ".txt"), w, h)
                b,s,c = predict_tiled(model, img) if tiled else predict(model,img)
                record = match(gt,b,s,c)
                record["file"] = img_path.name
                cache.append(record)
                details = detailed_errors(gt,b,s,c)
                cnt = Counter("TP" if z["jenis"] == "TP" else "FP" if z["jenis"].startswith("FP") else "FN" for z in details)
                n_tp,n_fp,n_fn = cnt["TP"],cnt["FP"],cnt["FN"]
                image_rows.append({"file": img_path.name, "skenario": scenario,
                                   "GT_objek": len(gt), "pred_conf025": int((s>=CONF_OP).sum()),
                                   "TP_objek": n_tp, "FP_objek": n_fp, "FN_objek": n_fn,
                                   "semua_objek_benar": bool(n_fp==0 and n_fn==0),
                                   "image_memiliki_cacat": bool(len(gt)), "image_ada_prediksi": bool((s>=CONF_OP).any())})
                for z in details:
                    object_rows.append({"file": img_path.name, "skenario": scenario,
                                        **{k:v for k,v in z.items() if k!="bbox"},
                                        **dict(zip(("x1","y1","x2","y2"), z["bbox"]))})
                do_preview = INTERAKTIF or SAVE_PREVIEW=="all" or (SAVE_PREVIEW=="errors" and (n_fp or n_fn))
                if do_preview:
                    pic = preview(img,gt,details)
                    pic_path = folder / "preview" / f"{img_path.stem}.jpg"
                    pic_path.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(pic_path),pic)
                print(f"[{scenario}] {idx}/{len(images)} {img_path.name} | GT:{len(gt)} TP:{n_tp} FP:{n_fp} FN:{n_fn} | {'TRUE' if not(n_fp or n_fn) else 'FALSE'}")
                if INTERAKTIF:
                    penilaian = show_one(
                        pic,
                        f"Evaluasi - {scenario} - {img_path.name}"
                        )
                    
                    if penilaian is None:
                        stopped = True
                        break
                    
                    image_rows[-1]["penilaian_manual"] = penilaian
            headers = list(dict.fromkeys(
                key for row in image_rows for key in row
                ))
            
            save_csv(
                folder / "per_gambar.csv",
                image_rows,
                headers
            )
            save_csv(folder/"per_objek.csv",object_rows,["file","skenario","jenis","kelas_gt","kelas_pred","confidence","IoU","x1","y1","x2","y2"])
            per_class, agg = metrics(cache)
            save_csv(folder/"rekap_per_kelas.csv",per_class,list(per_class[0]))
            summary = {"skenario":scenario,"n_gambar":len(cache),**agg}
            for k, row in enumerate(per_class):
                for metric in AP_LABELS:
                    summary[f"{metric}_{NAMA_KELAS[k]}"] = row[metric]
            summaries.append(summary)
            caches[scenario] = cache
            print("RINGKASAN", summary)
            if stopped:
                break
        if stopped:
            break
    if not summaries:
        raise ValueError("Tidak ada skenario berhasil dievaluasi")
    save_csv(out/"ringkasan_empat_skenario.csv",summaries,list(summaries[0]))
    if val_rows:
        comparisons=[]
        by_name={r["model"]:r for r in val_rows}
        for row in summaries:
            if not row["skenario"].endswith("_notile"):
                continue
            name=row["skenario"].removesuffix("_notile")
            ref=by_name[name]
            d50=row["mAP50"]-ref["mAP50_ultralytics"]
            d95=row["mAP50-95"]-ref["mAP50-95_ultralytics"]
            comparisons.append({**ref,"skenario":row["skenario"],"mAP50_manual":row["mAP50"],
                                "mAP50-95_manual":row["mAP50-95"],"selisih_mAP50":d50,
                                "selisih_mAP50-95":d95,"peringatan":abs(d50)>TOLERANSI_MAP or abs(d95)>TOLERANSI_MAP})
        if comparisons:
            save_csv(out/"validasi_ultralytics.csv",comparisons,list(comparisons[0]))
            for c in comparisons:
                print("VALIDASI", c["skenario"], "selisih mAP50", round(c["selisih_mAP50"],4),
                      "mAP50-95",round(c["selisih_mAP50-95"],4),
                      "PERLU AUDIT" if c["peringatan"] else "dalam toleransi")
    if not stopped and len(caches)>1 and N_BOOT:
        all_classes = {k for k,count in enumerate(report["jumlah_gt_per_kelas"].values()) if count>0}
        b_rows, missed = bootstrap(caches,list(caches),all_classes)
        if b_rows:
            save_csv(out/"bootstrap_ci.csv",b_rows,list(b_rows[0]))
        print(f"Bootstrap valid: {N_BOOT-missed}/{N_BOOT}; gagal resampling: {missed}")
    if stopped:
        print("DIHENTIKAN OLEH PENGGUNA: hasil parsial, JANGAN dijadikan hasil final paper.")
    print("Selesai. Output:",out.resolve())


if __name__ == "__main__":
    main()