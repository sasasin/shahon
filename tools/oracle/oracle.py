#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime", "numpy", "pillow"]
# ///
"""
CPU oracle for shahon using ONNX Runtime (CPUExecutionProvider).

Subcommands:
  dump  Dump deterministic input/output reference tensors for a single ONNX model
        as raw little-endian binary files + manifest.json (for GPU-vs-CPU diff tests).
  ocr   Run end-to-end OCR on image files (requires a built textline_detect binary)
        and optionally compare against expected .txt files.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DEFAULT_MODEL_DIR = "./models"
HF_REPO_DIR = "models--lithium0003--findtextCenterNet"
REQUIRED_MODEL_FILES = ("TextDetector.onnx", "TransformerEncoder.onnx", "TransformerDecoder.onnx")


def _hf_cache_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    for cand in (
        Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME", "").strip() else None,
        Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub" if os.environ.get("XDG_CACHE_HOME", "").strip() else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    ):
        if cand is not None and cand not in dirs:
            dirs.append(cand)
    return dirs


def _has_all_models(directory: Path) -> bool:
    return all((directory / name).is_file() for name in REQUIRED_MODEL_FILES)


def _find_in_hf_cache() -> Path | None:
    for hub in _hf_cache_hub_dirs():
        base = hub / HF_REPO_DIR
        ref_main = base / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev:
                cand = base / "snapshots" / rev
                if _has_all_models(cand):
                    return cand
        snaps = base / "snapshots"
        if snaps.is_dir():
            best_dir: Path | None = None
            best_mtime = -1
            for entry in snaps.iterdir():
                if not entry.is_dir() or not _has_all_models(entry):
                    continue
                mt = max((entry / name).stat().st_mtime_ns for name in REQUIRED_MODEL_FILES)
                if mt > best_mtime:
                    best_mtime = mt
                    best_dir = entry
            if best_dir is not None:
                return best_dir
    return None


def resolve_default_model_dir() -> str:
    env_dir = os.environ.get("SHAHON_MODEL_DIR", "").strip()
    if env_dir:
        return env_dir
    hf_dir = _find_in_hf_cache()
    if hf_dir is not None:
        return str(hf_dir)
    return DEFAULT_MODEL_DIR
MODULO_LIST = (1091, 1093, 1097)
MOD_PROD = 1091 * 1093 * 1097
MOD_INV_0_1 = pow(1091, -1, 1093)
MOD_INV_0_2 = pow(1091, -1, 1097)
MOD_INV_1_2 = pow(1093, -1, 1097)


def decode_id(b0: int, b1: int, b2: int) -> int:
    t0 = b0 % 1091
    t1 = ((b1 - t0) % 1093) * MOD_INV_0_1 % 1093
    u2 = t0 + t1 * 1091
    t2 = ((b2 - u2) % 1097) * MOD_INV_0_2 * MOD_INV_1_2 % 1097
    return (t0 + t1 * 1091 + t2 * 1091 * 1093) % MOD_PROD


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def softmax_last(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def dist_hist(hist: np.ndarray) -> float:
    s = hist.sum()
    if s == 0:
        return 0.0
    bins = np.arange(256, dtype=np.float64)
    mean = (bins * hist).sum() / s
    m1 = bins < mean
    s1, s2 = hist[m1].sum(), hist[~m1].sum()
    if s1 == 0 or s2 == 0:
        return 0.0
    k1 = (bins[m1] * hist[m1]).sum() / s1
    k2 = (bins[~m1] * hist[~m1]).sum() / s2
    dist1, dist2 = 256.0, abs(k1 - k2)
    while dist1 != dist2:
        dist1 = dist2
        m1 = np.abs(bins - k1) < np.abs(bins - k2)
        s1, s2 = hist[m1].sum(), hist[~m1].sum()
        if s1 == 0 or s2 == 0:
            return 0.0
        k1 = (bins[m1] * hist[m1]).sum() / s1
        k2 = (bins[~m1] * hist[~m1]).sum() / s2
        dist2 = abs(k1 - k2)
    return dist1


def cmd_dump(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(args.seed)

    feeds: dict[str, np.ndarray] = {}
    manifest = {"model": str(model_path), "seed": args.seed, "inputs": {}, "outputs": {}}

    for inp in sess.get_inputs():
        shape = [int(d) for d in inp.shape]
        if inp.type == "tensor(float)":
            if inp.name == "key_mask":
                arr = np.zeros(shape, dtype=np.float32)
                arr[..., shape[-1] // 2 :] = -np.inf
            elif inp.name == "image":
                arr = rng.random(shape, dtype=np.float32)
            else:
                arr = rng.standard_normal(shape, dtype=np.float32)
        elif inp.type == "tensor(int64)":
            arr = rng.integers(0, 1000, size=shape, dtype=np.int64)
            arr.flat[0] = 1  # SOT
        else:
            raise ValueError(f"Unsupported input type: {inp.name}: {inp.type}")
        feeds[inp.name] = arr
        bin_name = f"in_{inp.name}.bin"
        arr.tofile(out_dir / bin_name)
        manifest["inputs"][inp.name] = {"file": bin_name, "dtype": str(arr.dtype), "shape": shape}

    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, feeds)
    for name, arr in zip(out_names, outs):
        bin_name = f"out_{name}.bin"
        arr.tofile(out_dir / bin_name)
        manifest["outputs"][name] = {
            "file": bin_name,
            "dtype": str(arr.dtype),
            "shape": [int(d) for d in arr.shape],
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote oracle reference to {out_dir}")
    return 0


def cmd_ocr(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    det_sess = ort.InferenceSession(str(model_dir / "TextDetector.onnx"), providers=["CPUExecutionProvider"])
    enc_sess = ort.InferenceSession(str(model_dir / "TransformerEncoder.onnx"), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(model_dir / "TransformerDecoder.onnx"), providers=["CPUExecutionProvider"])

    step_ratio = 0.66
    step = int(768 * step_ratio)
    detect_cut_off = 0.35
    blank_cutoff = 20.0
    mismatches = 0

    for img_str in args.images:
        img_path = Path(img_str)
        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        img_bgr = np.array(im)[:, :, ::-1]
        height, width, _ = img_bgr.shape

        im_w = (768 // 4) if width < 768 else (((width + 768) // step + 1) * step) // 4
        im_h = (768 // 4) if height < 768 else (((height + 768) // step + 1) * step) // 4
        lineimg = np.zeros((im_h, im_w), dtype=np.float32)
        sepimg = np.zeros((im_h, im_w), dtype=np.float32)
        locations = []
        glyphfeatures = []
        s = 192

        for yi in range(0, max(step, height), step):
            for xi in range(0, max(step, width), step):
                tile = np.ones((768, 768, 3), dtype=np.float32)
                crop = img_bgr[yi : min(yi + 768, height), xi : min(xi + 768, width)]
                tile[: crop.shape[0], : crop.shape[1]] = crop.astype(np.float32) / 255.0
                maps, feat = det_sess.run(["heatmap", "feature"], {"image": np.transpose(tile, (2, 0, 1))[None, ...]})
                maps, feat = maps[0], feat[0]

                ys, xs = np.arange(s), np.arange(s)
                yv = (yi + ys * 4) < height
                if yi > 0:
                    yv &= ys >= s * (1 - step_ratio) / 2
                if height > 768 and yi <= height - 768:
                    yv &= ys <= s * (1 - (1 - step_ratio) / 2)
                xv = (xi + xs * 4) < width
                if xi > 0:
                    xv &= xs >= s * (1 - step_ratio) / 2
                if width > 768 and xi <= width - 768:
                    xv &= xs <= s * (1 - (1 - step_ratio) / 2)
                yy, xx = np.where(np.outer(yv, xv))
                if yy.size == 0:
                    continue
                y_is, x_is = yi // 4 + yy, xi // 4 + xx
                lineimg[y_is, x_is] = np.maximum(lineimg[y_is, x_is], sigmoid(maps[4, yy, xx]))
                sepimg[y_is, x_is] = np.maximum(sepimg[y_is, x_is], sigmoid(maps[5, yy, xx]))
                pp_all = sigmoid(maps[1, yy, xx])
                keep = pp_all > detect_cut_off
                if not np.any(keep):
                    continue
                py, px, pp = yy[keep], xx[keep], pp_all[keep]
                for idx in np.argsort(-pp):
                    y, x, pval = int(py[idx]), int(px[idx]), float(pp[idx])
                    w = math.exp(float(maps[2, y, x]) - 3.0) * 1024.0
                    h = math.exp(float(maps[3, y, x]) - 3.0) * 1024.0
                    if w * h <= 0:
                        continue
                    locations.append((
                        pval,
                        float(x * 4 + xi),
                        float(y * 4 + yi),
                        w,
                        h,
                        float(sigmoid(maps[6, y, x])),
                        float(sigmoid(maps[7, y, x])),
                        float(sigmoid(maps[8, y, x])),
                        float(sigmoid(maps[9, y, x])),
                    ))
                    glyphfeatures.append(feat[:, y, x].copy())

        valid_idx = []
        for i, loc in enumerate(locations):
            _, cx, cy, w, h, *_ = loc
            x0, x1 = max(0, int(cx - w / 2)), min(width, int(cx + w / 2))
            y0, y1 = max(0, int(cy - h / 2)), min(height, int(cy + h / 2)) + 1
            patch = img_bgr[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            max_d = max(dist_hist(np.bincount(patch[:, :, ch].ravel(), minlength=256)) for ch in range(3))
            if max_d > blank_cutoff:
                valid_idx.append(i)

        valid_idx.sort(key=lambda i: locations[i][0], reverse=True)
        selected = []
        for i in valid_idx:
            pval, cx, cy, w, h, *_ = locations[i]
            if pval < detect_cut_off:
                break
            area0 = w * h
            passed = True
            fh, fw = int(h + 1), int(w + 1)
            fill_map = None
            for j in selected:
                _, cx1, cy1, w1, h1, *_ = locations[j]
                area1 = w1 * h1
                ix0, iy0 = max(cx - w / 2, cx1 - w1 / 2), max(cy - h / 2, cy1 - h1 / 2)
                ix1, iy1 = min(cx + w / 2, cx1 + w1 / 2), min(cy + h / 2, cy1 + h1 / 2)
                inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
                union = area0 + area1 - inter
                iou = inter / union if union > 0 else 0.0
                if iou > 0.5 or inter > area0 * 0.75:
                    passed = False
                    break
                if iou > 0:
                    if fill_map is None:
                        fill_map = np.zeros((fh, fw), dtype=bool)
                    p1x, p2x = max(0, int(ix0 - (cx - w / 2))), min(fw, int(ix1 - (cx - w / 2) + 1))
                    p1y, p2y = max(0, int(iy0 - (cy - h / 2))), min(fh, int(iy1 - (cy - h / 2) + 1))
                    fill_map[p1y:p2y, p1x:p2x] = True
                    if fill_map.sum() / (fh * fw) > 0.5:
                        passed = False
                        break
            if passed:
                ix, iy = int(cx / 4), int(cy / 4)
                if 0 <= ix < im_w and 0 <= iy < im_h and sepimg[iy, ix] > 0.5:
                    passed = False
            if passed:
                selected.append(i)

        locs = [locations[i] for i in selected]
        feats = [glyphfeatures[i] for i in selected]

        boxes = []
        if locs:
            buf = bytearray()
            buf += struct.pack("<iii", 0, im_w, im_h)
            buf += lineimg.astype(np.float32).tobytes()
            buf += sepimg.astype(np.float32).tobytes()
            buf += struct.pack("<i", len(locs))
            for loc in locs:
                buf += struct.pack("<8f", *loc[1:9])
            cmd = [
                args.textline_bin,
                "--ruby_cutoff=0.25",
                "--rubybase_cutoff=0.75",
                "--space_cutoff=0.5",
                "--emphasis_cutoff=0.5",
                "--line_valueth=0.25",
                "--sep_valueth=0.15",
                "--sep_valueth2=0.2",
                "--allowwidth_next_block=1.0",
            ]
            proc = subprocess.run(cmd, input=bytes(buf), capture_output=True, check=True)
            out_n = struct.unpack_from("<i", proc.stdout, 0)[0]
            boxes = [struct.unpack_from("<5i", proc.stdout, 4 + i * 20) for i in range(out_n)]

        features = []
        prev_block, prev_idx, vertical = 0, 0, 0
        for bid, block, idx, subidx, subtype in boxes:
            if bid < 0 or bid >= len(feats):
                continue
            if prev_block != block:
                prev_block = block
                g = np.zeros(106, dtype=np.float32)
                g[100], g[105] = 5.0 * vertical, 5.0
                features.append(g)
                prev_idx = -1
            if prev_idx != idx:
                prev_idx = idx
                g = np.zeros(106, dtype=np.float32)
                g[100], g[105] = 5.0 * vertical, 5.0
                features.append(g)
            ruby = 1 if (subtype & 6) == 6 else 0
            rubybase = 1 if (subtype & 6) == 2 else 0
            space = 1 if (subtype & 8) == 8 else 0
            emphasis = 1 if (subtype & 16) == 16 else 0
            vertical = 1 if (subtype & 1) == 1 else 0
            g = np.zeros(106, dtype=np.float32)
            g[:100] = feats[bid]
            g[100:106] = [vertical * 5.0, rubybase * 5.0, ruby * 5.0, space * 5.0, emphasis * 5.0, 0.0]
            features.append(g)

        feat_arr = np.array(features, dtype=np.float32) if features else np.zeros((0, 106), dtype=np.float32)
        max_len = 100
        sot = np.array([5.0 if i % 2 == 0 else -5.0 for i in range(100)] + [0.0] * 6, dtype=np.float32)
        eot = np.array([-5.0 if i % 2 == 0 else 5.0 for i in range(100)] + [0.0] * 6, dtype=np.float32)
        result_txt = []
        cur_i, prev_j, keep_back = 0, 0, 0
        max_features = len(feat_arr)
        while cur_i < max_features:
            r, st = 0, 0
            for k in range(cur_i, min(cur_i + max_len - 3, max_features)):
                if feat_arr[k, 103] > 0:
                    r += 1
                if st == 0 and feat_arr[k, 101] > 0:
                    r += 3
                    st = 1
                elif st == 1 and feat_arr[k, 102] > 0:
                    st = 2
                elif st == 2 and feat_arr[k, 102] == 0:
                    st = 0
            cur_j = min(max_features, cur_i + (max_len - 3 - r))
            for j in range(cur_i + 1, cur_j):
                if feat_arr[j, 100] != feat_arr[cur_i, 100]:
                    cur_j = j
                    break
            if cur_j < max_features - 1 and cur_i + 1 < cur_j - 1:
                for j in range(cur_i + 1, cur_j - 1):
                    if feat_arr[j, 105] > 0 and feat_arr[j + 1, 105] > 0:
                        cur_j = j + 2
                        break
            if cur_j < max_features and cur_j > 1 and feat_arr[cur_j - 1, 105] == 0:
                for j in range(cur_j - 1, cur_i, -1):
                    if feat_arr[j, 101] == 0 and feat_arr[j, 102] == 0:
                        cur_j = j + 1
                        break
            if prev_j == cur_j:
                keep_back, cur_i = 0, cur_j
                continue
            enc_in = np.zeros((1, max_len, 106), dtype=np.float32)
            enc_in[0, 0] = sot
            n = cur_j - cur_i
            enc_in[0, 1 : 1 + n] = feat_arr[cur_i:cur_j]
            enc_in[0, 1 + n] = eot
            key_mask = np.full((1, 1, 1, max_len), -np.inf, dtype=np.float32)
            key_mask[0, 0, 0, : 2 + n] = 0.0
            enc_out = enc_sess.run(["encoder_output"], {"encoder_input": enc_in, "key_mask": key_mask})[0]
            dec_in = np.full((1, max_len), 3, dtype=np.int64)
            dec_in[0, 0] = 1
            pred_output = [0] * max_len
            for k in range(8):
                m1, m2, m3 = dec_sess.run(
                    ["modulo_1091", "modulo_1093", "modulo_1097"],
                    {"encoder_output": enc_out, "decoder_input": dec_in, "key_mask": key_mask},
                )
                p1, p2, p3 = softmax_last(m1[0]), softmax_last(m2[0]), softmax_last(m3[0])
                t1, t2, t3 = np.argsort(-p1, axis=-1)[:, :5], np.argsort(-p2, axis=-1)[:, :5], np.argsort(-p3, axis=-1)[:, :5]
                chosen = []
                for i in range(max_len):
                    cands = []
                    for id1 in t1[i]:
                        v1 = float(p1[i, id1])
                        if cands and v1 < 0.1:
                            break
                        for id2 in t2[i]:
                            v2 = float(p2[i, id2])
                            if cands and v2 < 0.1:
                                break
                            for id3 in t3[i]:
                                v3 = float(p3[i, id3])
                                if cands and v3 < 0.1:
                                    break
                                if v1 <= 0 or v2 <= 0 or v3 <= 0:
                                    continue
                                prob = math.exp((math.log(v1) + math.log(v2) + math.log(v3)) / 3.0)
                                cands.append((decode_id(int(id1), int(id2), int(id3)), prob))
                    cands.sort(key=lambda x: -x[1])
                    code, pcode = cands[0]
                    for c, pc in cands:
                        if c <= 0x3FFFF:
                            code, pcode = c, pc
                            break
                    chosen.append((code, pcode))
                    pred_output[i] = code
                if k > 0 and sum(1 for c, pc in chosen if c == 0 or pc > 0.99) == max_len:
                    break
                if k < 7:
                    p_th = 1.0 - float(k + 1) / 8.0
                    for i in range(max_len - 1):
                        dec_in[0, i + 1] = 3 if chosen[i][1] < p_th else chosen[i][0]
            predstr = []
            for c in pred_output:
                if c == 0 or c == 2:
                    break
                predstr.append(0xFFFD if (0xD800 <= c <= 0xDFFF or c > 0x3FFFF) else c)
            result_txt.extend(predstr[keep_back:])
            if cur_j < max_features:
                prev_j, keep_back, cur_i = cur_j, 0, cur_j
            else:
                break

        raw = "".join(chr(c) for c in result_txt)
        text = re.sub(r"\uFFF9(.*?)\uFFFA(.*?)\uFFFB", r"｜\1《\2》", raw)
        print(f"=== {img_path.name} ({width}x{height}, boxes={len(locs)}->{len(boxes)}) ===")
        print(text)
        if args.compare_txt:
            exp_path = Path(str(img_path) + ".txt")
            if exp_path.exists():
                expected = exp_path.read_text(encoding="utf-8")
                if text.strip() != expected.strip():
                    print(f"MISMATCH against {exp_path}: expected {expected!r}, got {text!r}", file=sys.stderr)
                    mismatches += 1
                else:
                    print(f"[EXACT_MATCH] {exp_path.name}")
    return 1 if mismatches else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU oracle for shahon")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump", help="Dump input/output reference tensors for one ONNX model")
    p_dump.add_argument("--model", required=True, help="Path to ONNX model")
    p_dump.add_argument("--out-dir", required=True, help="Directory to write .bin and manifest.json")
    p_dump.add_argument("--seed", type=int, default=42, help="RNG seed")

    p_ocr = sub.add_parser("ocr", help="Run end-to-end OCR using CPU ORT + textline_detect binary")
    p_ocr.add_argument("--model-dir", default=resolve_default_model_dir())
    p_ocr.add_argument("--textline-bin", required=True, help="Path to Linux textline_detect binary")
    p_ocr.add_argument("--compare-txt", action="store_true", help="Compare against <image>.txt if present")
    p_ocr.add_argument("images", nargs="+", help="Image paths")

    args = parser.parse_args()
    if args.cmd == "dump":
        return cmd_dump(args)
    if args.cmd == "ocr":
        return cmd_ocr(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
