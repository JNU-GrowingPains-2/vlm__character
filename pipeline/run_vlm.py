"""1단계 [GPU]: 사진 여러 장에서 외형 라벨을 뽑는다 (Qwen3-VL-8B-Instruct, RunPod RTX 4090에서 검증).

    python pipeline/run_vlm.py --manifest manifest/photos.csv --photos photos

manifest 는 image, gender 열이 있는 CSV (config/manifest_example.csv 참고).
결과는 out/labels.jsonl 에 한 줄씩 쌓인다. 끊겨도 다시 실행하면 끝난 사진은 건너뛴다.
사진은 이 서버 안에서만 읽고, 밖으로 보내지 않는다.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import character as ch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="image, gender 열이 있는 CSV")
    ap.add_argument("--photos", default="photos", help="사진 폴더")
    ap.add_argument("--out", default="out/labels.jsonl")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8-sig")))
    missing = [r["image"] for r in rows if not (Path(a.photos) / r["image"]).exists()]
    if missing:
        sys.exit(f"사진 {len(missing)}장이 없다. 예: {missing[0]}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["image"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [r for r in rows if r["image"] not in done]
    print(f"전체 {len(rows)}장 중 새로 할 것 {len(todo)}장")
    if not todo:
        return

    import torch
    import transformers
    t0 = time.perf_counter()
    vlm = ch.load_vlm()
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "python": platform.python_version(),
           "model": ch.VLM_MODEL_ID, "generation": ch.VLM_GEN, "model_load_s": round(time.perf_counter() - t0, 1)}
    print(env, flush=True)
    ch.extract_labels(vlm, Path(a.photos) / todo[0]["image"])  # 워밍업 1회 (기록 안 함: 첫 실행은 느림)

    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            labels, info = ch.extract_labels(vlm, Path(a.photos) / r["image"])
            f.write(json.dumps({"image": r["image"], "gender": r.get("gender", ""), "labels": labels,
                                "ok": labels is not None and not info["problems"], **info, **env},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {r['image']} {info['seconds']}초 형식 {'OK' if not info['problems'] else info['problems']}",
                  flush=True)


if __name__ == "__main__":
    main()
