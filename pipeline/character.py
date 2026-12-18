"""방법 ① 본 파이프라인의 핵심 함수: 사진 + 성별 → 외형 라벨 → 설명문 → 캐릭터 그림.

서버에서는 이 파일의 함수를 가져다 쓴다. 다른 스크립트(run_vlm, build_image_prompts,
generate_images_openai)도 모두 이 함수들을 쓴다.

    from pipeline.character import load_vlm, extract_labels, build_prompt, generate_image

    vlm = load_vlm()                                   # 서버 시작할 때 한 번 [GPU]
    labels, info = extract_labels(vlm, "child.jpg")    # 사진 → 라벨 JSON (약 11초)
    prompt = build_prompt(labels, gender="girl")       # 라벨 → 설명문 (코드, AI 없음)
    png = generate_image(prompt)                       # 설명문 → 캐릭터 PNG 바이트 (약 11초)

한 장을 끝까지 돌려 보기 (GPU 서버, OPENAI_API_KEY 필요):
    python pipeline/character.py --photo child.jpg --gender girl --out out/demo.png

- 사진은 VLM에만 들어간다. 그림 AI(OpenAI API)에는 설명문(글)만 보낸다.
- 성별은 VLM이 판단하지 않고 입력값을 쓴다 (서비스에서는 부모 입력).
"""
import argparse
import base64
import json
import re
import time
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 레포 루트
CONFIG = ROOT / "config"

VLM_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
VLM_GEN = dict(max_new_tokens=1024, do_sample=False)  # greedy: 같은 사진이면 같은 답
PHOTO_LONG_SIDE = 512  # 사진은 자르지 않고 긴 변만 512px로 줄인다

IMAGE_MODEL = "gpt-image-1.5"
IMAGE_SIZE = "1024x1024"
IMAGE_QUALITY = "medium"
DEFAULT_STYLE = "haru_s1"

# CelebA 속성 24개 (yes / no / unsure) - 성별(Male)은 입력값으로 받으므로 묻지 않는다
ATTRS = ["Bald", "Bangs", "Black_Hair", "Blond_Hair", "Brown_Hair", "Straight_Hair", "Wavy_Hair",
         "Chubby", "Double_Chin", "High_Cheekbones", "Oval_Face", "Pale_Skin", "Rosy_Cheeks",
         "Arched_Eyebrows", "Bushy_Eyebrows", "Big_Nose", "Pointy_Nose", "Big_Lips", "Eyeglasses",
         "Wearing_Earrings", "Wearing_Hat", "Wearing_Necklace", "Smiling", "Mouth_Slightly_Open"]
# CelebAMask-HQ 부위 13개 (1~2문장 서술, 없으면 "none", 안 보이면 "not visible")
PARTS = ["skin", "nose", "eye_g", "eye", "brow", "ear", "mouth", "lip", "hair",
         "hat", "ear_r", "neck_l", "neck"]

GENDER_WORDS = {"girl": "girl", "boy": "boy", "f": "girl", "m": "boy", "female": "girl", "male": "boy",
                "여": "girl", "남": "boy", "여자": "girl", "남자": "boy"}


# ---------- 1. 사진 → 라벨 (VLM, GPU) ----------
def load_photo(path_or_bytes):
    """사진을 열어 회전 정보(EXIF)를 반영하고 긴 변을 512px로 줄인다. 자르지 않는다."""
    from PIL import Image, ImageOps
    src = BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    k = PHOTO_LONG_SIDE / max(im.size)
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    return im


def load_vlm(model_id=VLM_MODEL_ID):
    """VLM을 GPU에 올린다. 서버에서는 시작할 때 한 번만 부른다 (약 17GB, VRAM 약 18GB)."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    processor = AutoProcessor.from_pretrained(model_id)
    prompt = (CONFIG / "vlm_prompt.txt").read_text(encoding="utf-8")
    return {"model": model, "processor": processor, "prompt": prompt, "model_id": model_id}


def parse_labels(text):
    """VLM 답에서 JSON을 꺼내 빠진 항목·잘못된 값을 검사한다. (labels, problems) 를 돌려준다."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as e:
        return None, [f"json_error: {e}"]
    a, p = obj.get("attributes", {}), obj.get("parts", {})
    problems = [f"missing_attr:{k}" for k in ATTRS if k not in a]
    problems += [f"bad_value:{k}={a[k]}" for k in ATTRS if k in a and a[k] not in ("yes", "no", "unsure")]
    problems += [f"missing_part:{k}" for k in PARTS if k not in p]
    return {"attributes": a, "parts": p}, problems


def extract_labels(vlm, photo):
    """사진(경로 또는 바이트) 1장 → 외형 라벨. (labels, info) 를 돌려준다.

    labels = {"attributes": {속성: yes/no/unsure}, "parts": {부위: 문장}}  (형식이 깨지면 None)
    info   = {"seconds", "output_tokens", "problems", "raw"}
    """
    import torch
    model, processor = vlm["model"], vlm["processor"]
    messages = [{"role": "user", "content": [{"type": "image", "image": load_photo(photo)},
                                             {"type": "text", "text": vlm["prompt"]}]}]
    t0 = time.perf_counter()
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, **VLM_GEN)
    n_in = inputs["input_ids"].shape[1]
    text = processor.decode(out[0, n_in:], skip_special_tokens=True)
    sec = time.perf_counter() - t0
    labels, problems = parse_labels(text)
    return labels, {"seconds": round(sec, 3), "output_tokens": int(out.shape[1] - n_in),
                    "problems": problems, "raw": text}


# ---------- 2. 라벨 → 설명문 (코드, AI 없음) ----------
def describe(labels, gender):
    """라벨 → 외형 문장. 성별(입력값) + yes인 속성 + 부위 서술 (none / not visible 은 뺀다).

    그림 AI는 '~가 없다'는 말을 잘 따르지 않아서, no / unsure 인 속성은 아예 넣지 않는다.
    """
    sex = GENDER_WORDS.get(str(gender).strip().lower(), "child")
    attrs = labels.get("attributes", {})
    traits = [sex] + [k.replace("_", " ").lower() for k in ATTRS if attrs.get(k) == "yes"] + ["young"]
    out = [", ".join(traits)]
    for k in PARTS:
        v = str(labels.get("parts", {}).get(k, "")).strip().rstrip(".")
        if v and v.lower() != "none" and not v.lower().startswith("not visible"):
            out.append(f"{k}: {v}")
    return "; ".join(out)


def load_style(name=DEFAULT_STYLE):
    return (CONFIG / "styles" / f"{name}.txt").read_text(encoding="utf-8").strip()


def build_prompt(labels, gender, style=DEFAULT_STYLE):
    """그림 AI에 보낼 설명문. 아이마다 달라지는 것은 가운데 외형 문장뿐이고 나머지는 고정이다."""
    return ("A children's storybook character portrait of one young child, framed like an ID photo: "
            "head and shoulders, facing straight forward, centered. "
            f"The child has these visual traits: {describe(labels, gender)}. "
            "The child wears a plain white short-sleeved t-shirt. "
            "Plain soft off-white background with a slight warm beige tint, nothing else in the background. "
            f"Rendered in this style: {load_style(style)} Keep every listed trait.")


# ---------- 3. 설명문 → 캐릭터 그림 (OpenAI API) ----------
def generate_image(prompt, client=None, retries=2):
    """설명문만 보내 캐릭터 PNG 바이트를 받는다. (png_bytes, info) 를 돌려준다.

    키는 환경 변수 OPENAI_API_KEY 에서 읽는다. 일시 오류(연결·서버·요청 한도)는 retries 번까지 다시 시도한다.
    """
    from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
    client = client or OpenAI()
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            res = client.images.generate(model=IMAGE_MODEL, prompt=prompt, size=IMAGE_SIZE, quality=IMAGE_QUALITY, n=1)
        except (APIConnectionError, RateLimitError) as e:
            err = e
        except APIStatusError as e:
            if e.status_code < 500:
                raise  # 키·권한·요청 내용 문제는 다시 해도 같다
            err = e
        else:
            usage = res.usage.model_dump() if getattr(res, "usage", None) else None
            return base64.b64decode(res.data[0].b64_json), {
                "seconds": round(time.perf_counter() - t0, 3), "attempts": attempt + 1, "usage": usage,
                "model": IMAGE_MODEL, "size": IMAGE_SIZE, "quality": IMAGE_QUALITY}
        if attempt < retries:
            time.sleep(2 * (attempt + 1))
    raise err


# ---------- 한 장 끝까지 ----------
def make_character(vlm, photo, gender, style=DEFAULT_STYLE, client=None):
    """사진 + 성별 → (png_bytes, 기록). 라벨 형식이 깨지면 ValueError."""
    labels, vlm_info = extract_labels(vlm, photo)
    if labels is None or vlm_info["problems"]:
        raise ValueError(f"VLM 라벨 형식 오류: {vlm_info['problems']}")
    prompt = build_prompt(labels, gender, style)
    png, img_info = generate_image(prompt, client)
    return png, {"labels": labels, "prompt": prompt, "vlm": vlm_info, "image": img_info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", required=True)
    ap.add_argument("--gender", required=True, help="girl / boy (여 / 남)")
    ap.add_argument("--style", default=DEFAULT_STYLE, help="config/styles/ 안의 파일 이름 (확장자 빼고)")
    ap.add_argument("--out", default="out/demo.png")
    a = ap.parse_args()
    vlm = load_vlm()
    png, rec = make_character(vlm, a.photo, a.gender, a.style)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    rec["vlm"].pop("raw")
    out.with_suffix(".json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}  (VLM {rec['vlm']['seconds']}초 + 그림 {rec['image']['seconds']}초)")


if __name__ == "__main__":
    main()
