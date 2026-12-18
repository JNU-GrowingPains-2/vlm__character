"""3단계 (GPU 필요 없음): 설명문만 보고 gpt-image-1.5가 캐릭터를 그린다. 사진은 보내지 않는다.

준비 (API 키는 코드나 채팅에 적지 말고 환경 변수로):
    $env:OPENAI_API_KEY = "..."          # PowerShell
    export OPENAI_API_KEY=...            # Linux

    python pipeline/generate_images_openai.py --prompts out/image_prompts.json --dry-run
    python pipeline/generate_images_openai.py --prompts out/image_prompts.json

- 생성 전에 장수를 보여 주고 확인을 받는다 (--yes 로 생략). --dry-run 은 목록만 보여 준다.
- 이미 만든 그림은 건너뛴다 (다시 실행해도 다시 결제되지 않음).
- 그림마다 설명문, 걸린 시간, 토큰 사용량을 out/generated/generation_log.jsonl 에 남긴다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import character as ch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="out/image_prompts.json")
    ap.add_argument("--out", default="out/generated")
    ap.add_argument("--limit", type=int, default=0, help="새로 만들 장수 제한 (0이면 전부)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    prompts = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(img, p, out / f"{Path(img).stem}.png") for img, p in prompts.items()]
    todo = [t for t in todo if not t[2].exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"전체 {len(prompts)}장 중 새로 만들 것 {len(todo)}장 ({ch.IMAGE_MODEL}, {ch.IMAGE_SIZE}, {ch.IMAGE_QUALITY})")
    if a.dry_run or not todo:
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY 환경 변수가 없습니다. 맨 위 '준비'를 보고 설정하세요.")
    if not a.yes and input(f"{len(todo)}장을 생성합니다. 요금이 발생합니다. 진행할까요? [y/N] ").strip().lower() != "y":
        sys.exit("취소했습니다.")

    from openai import OpenAI
    client = OpenAI()
    failed = []
    with open(out / "generation_log.jsonl", "a", encoding="utf-8") as log:
        for i, (img, prompt, dst) in enumerate(todo, 1):
            try:
                png, info = ch.generate_image(prompt, client)
            except Exception as e:  # 한 장이 실패해도 나머지는 계속
                if i == 1:
                    raise  # 첫 장부터 실패하면 키·설정 문제일 가능성이 커서 멈춘다
                failed.append(img)
                log.write(json.dumps({"image": img, "ok": False, "error": str(e), "prompt": prompt}, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(todo)}] 실패 {img}: {e}")
                continue
            dst.write_bytes(png)
            log.write(json.dumps({"image": img, "ok": True, "file": dst.name, "prompt": prompt, **info}, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{i}/{len(todo)}] {dst.name} {info['seconds']}초")
    if failed:
        print(f"실패 {len(failed)}장 (다시 실행하면 실패분만 다시 만든다): {failed}")


if __name__ == "__main__":
    main()
