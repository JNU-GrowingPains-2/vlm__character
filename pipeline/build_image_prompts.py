"""2단계 (GPU 필요 없음): 라벨 → 그림 AI에 보낼 설명문. AI를 쓰지 않고 정해진 문장 틀에 채운다.

    python pipeline/build_image_prompts.py --labels out/labels.jsonl --style haru_s1

규칙 (pipeline/character.py 의 describe, build_prompt):
  - 성별은 입력값 (labels.jsonl 의 gender 칸 = manifest 의 gender)
  - 속성은 yes 인 것만 넣는다 (그림 AI는 '~가 없다'를 잘 따르지 않음)
  - 부위 서술은 VLM 문장을 그대로 넣되 none / not visible 은 뺀다
  - 구도(증명사진, 정면), 옷(흰 반팔 티), 배경(오프화이트), 그림체는 모든 아이에게 같다
결과: out/image_prompts.json  {"사진파일명": "설명문", ...}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import character as ch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="out/labels.jsonl")
    ap.add_argument("--style", default=ch.DEFAULT_STYLE, help="config/styles/ 안의 파일 이름 (확장자 빼고)")
    ap.add_argument("--out", default="out/image_prompts.json")
    a = ap.parse_args()

    recs = {}
    for line in open(a.labels, encoding="utf-8"):
        r = json.loads(line)
        recs[r["image"]] = r  # 같은 사진이 여러 번 있으면 마지막 것
    prompts, skipped = {}, []
    for image, r in recs.items():
        if not r["ok"]:
            skipped.append(image)
            continue
        if not r.get("gender"):
            print(f"[주의] {image}: 성별 입력값이 없어 'child'로 씀")
        prompts[image] = ch.build_prompt(r["labels"], r.get("gender", ""), a.style)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(prompts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"설명문 {len(prompts)}개 → {a.out}")
    if skipped:
        print(f"라벨 형식 오류로 건너뜀 {len(skipped)}장: {skipped}")


if __name__ == "__main__":
    main()
