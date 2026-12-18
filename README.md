# 하루동화 캐릭터 생성 방법 ①: VLM 외형 분석 기반 생성 (본 파이프라인)

아이 사진 1장을 **VLM(Qwen3-VL-8B)이 읽어 외형 라벨 37개**를 뽑고, 그 라벨을 정해진 문장 틀에 채운 **설명문만으로** 그림 AI(gpt-image-1.5)가 기본 캐릭터를 그린다.

이 레포에는 **코드와 설정만** 있다. 아이 사진, 사진 목록, 라벨, VLM 출력, 생성 그림은 넣지 않는다 (AI-Hub 데이터 이용 정책).

작성: 김다예 (본 파이프라인, 라벨 37개 · 147명). 예비 실험(라벨 15개 · 평가 107명, VLM 3종 비교)은 [haru-vlm-model](https://github.com/JNU-GrowingPains-2/haru-vlm-model) 참고.

## 구성

| 부분 | 역할 | 파일 |
|---|---|---|
| Qwen3-VL-8B-Instruct | 사진을 보고 외형 라벨 37개를 답함 (JSON) | `pipeline/character.py` (`load_vlm`, `extract_labels`) |
| 라벨 정의·VLM 질문 | CelebA 속성 24개 + CelebAMask-HQ 부위 13개 | `config/vlm_prompt.txt` |
| 문장 틀 | 라벨 → 설명문 (코드, AI 없음) | `pipeline/character.py` (`describe`, `build_prompt`) |
| gpt-image-1.5 | 설명문만 보고 캐릭터를 그림 (사진은 보내지 않음) | `pipeline/character.py` (`generate_image`) |
| 그림체 | 하루동화 그림체 문장 | `config/styles/haru_s1.txt` |

## 흐름

```
아이 사진 + 성별(입력값)
  → 사진 전처리 (코드)          회전 보정, 긴 변 512px (자르지 않음)
  → Qwen3-VL-8B (GPU)           속성 24개 yes/no/unsure + 부위 13개 1~2문장 서술 (JSON, 1번 호출)
  → 문장 틀 (코드)              성별 + yes인 속성 + 부위 서술(none·not visible 제외)
  → 설명문                      + 고정 문장(증명사진 구도·흰 반팔 티·오프화이트 배경) + 그림체
  → gpt-image-1.5 (OpenAI API)  1024x1024, quality medium
  → 캐릭터 PNG
```

### 라벨 37개

- **속성 24개** (CelebA, yes / no / unsure): Bald, Bangs, Black_Hair, Blond_Hair, Brown_Hair, Straight_Hair, Wavy_Hair, Chubby, Double_Chin, High_Cheekbones, Oval_Face, Pale_Skin, Rosy_Cheeks, Arched_Eyebrows, Bushy_Eyebrows, Big_Nose, Pointy_Nose, Big_Lips, Eyeglasses, Wearing_Earrings, Wearing_Hat, Wearing_Necklace, Smiling, Mouth_Slightly_Open
- **부위 13개** (CelebAMask-HQ 19개 중 배경·옷 제외, 좌우 합침, 1~2문장 서술): skin, nose, eye_g, eye, brow, ear, mouth, lip, hair, hat, ear_r, neck_l, neck
- 성별(Male)은 VLM이 판단하지 않고 입력값을 쓴다. 나이(Young)는 항상 넣는다.

### 설명문 예시 (아이마다 달라지는 부분)

```
The child has these visual traits: boy, black hair, straight hair, chubby, high cheekbones, oval face,
pale skin, rosy cheeks, arched eyebrows, eyeglasses, young; eye_g: The eyeglasses have a thin, dark frame ...
```

no인 속성(예: Bangs, Smiling)은 넣지 않는다. 그림 AI는 '~가 없다'는 말을 잘 따르지 않기 때문이다.

## 설치

- VLM 단계: NVIDIA GPU 24GB (검증: RunPod RTX 4090, torch 2.8.0 + CUDA 12.9, transformers 5.24.1, Python 3.12). 모델 약 17GB, VRAM 약 18GB
- 설명문·그림 생성 단계: GPU 없는 PC (검증: Windows 11)

```bash
pip install -r requirements.txt
```

OpenAI API 키는 코드에 적지 않고 환경 변수로 넣는다.

```powershell
$env:OPENAI_API_KEY = "..."
```

## 사용

### 서버에서 (함수로 가져다 쓰기)

```python
from pipeline.character import load_vlm, make_character

vlm = load_vlm()                                          # 서버 시작할 때 한 번 [GPU]
png, record = make_character(vlm, "child.jpg", "girl")    # 사진 경로 또는 바이트, 성별
open("character.png", "wb").write(png)                    # record: 라벨, 설명문, 시간, 토큰
```

단계별로 나눠 쓸 수도 있다: `extract_labels` (사진 → 라벨) → `build_prompt` (라벨 → 설명문) → `generate_image` (설명문 → PNG). VLM과 그림 생성을 다른 서버에서 돌린다면 라벨(JSON)만 넘기면 된다.

### 한 장 돌려 보기

```bash
python pipeline/character.py --photo child.jpg --gender girl --out out/demo.png
```

### 여러 장 한 번에 (레포 루트에서)

```bash
python pipeline/run_vlm.py --manifest manifest/photos.csv --photos photos   # [GPU] 사진 → out/labels.jsonl
python pipeline/build_image_prompts.py --labels out/labels.jsonl            # 라벨 → out/image_prompts.json
python pipeline/generate_images_openai.py --prompts out/image_prompts.json --dry-run
python pipeline/generate_images_openai.py --prompts out/image_prompts.json  # → out/generated/*.png
```

- `manifest/photos.csv`는 `image, gender` 열 (`config/manifest_example.csv` 참고).
- `run_vlm.py`, `generate_images_openai.py`는 끊겨도 다시 실행하면 이어서 한다. 이미 만든 그림은 다시 결제하지 않는다.

## 걸리는 시간

| 단계 | 환경 | 장당 |
|---|---|---|
| VLM 라벨 추출 (Qwen3-VL-8B) | RunPod RTX 4090 | 평균 11.4초 · P50 11.3초 · P95 12.3초 (n=147) |
| 설명문 만들기 | 코드 | 0초에 가까움 |
| 그림 생성 (gpt-image-1.5, medium) | OpenAI API (네트워크 포함) | 평균 11.1초 · P50 10.8초 · P95 12.3초 (n=147 측정) |
| **사진 1장 → 캐릭터** | | **약 22초** |

- VLM 시간은 모델을 올리는 시간(약 4초)과 첫 실행 워밍업을 뺀, 답을 끝까지 쓰는 시간이다. 대부분(98%)이 답을 쓰는 시간이다.

## 설정

| 항목 | 값 |
|---|---|
| VLM 생성 | 샘플링 끔(greedy), 최대 1024 토큰, bfloat16 |
| 사진 전처리 | 회전 보정, 긴 변 512px, 자르지 않음 |
| 이미지 모델 | gpt-image-1.5, 1024x1024, quality medium |
| 고정 문장 | 증명사진 구도(머리~어깨, 정면), 흰 반팔 티셔츠, 오프화이트 배경 |
| 성별 | VLM이 판단하지 않고 입력값 사용 (서비스에서는 부모 입력) |

## 결과 요약 (147명)

- 라벨 형식: 147명 모두 빠진 항목·오류 없이 답함 (147/147)
- 머리·소품은 아이마다 갈렸다: 앞머리 98명 · 모자 35명 · 안경 14명이 yes
- 얼굴 세부는 쏠렸다: 계란형 얼굴(Oval_Face) 147명, 통통한 얼굴(Chubby) 146명이 yes, 뾰족한 코·숱 많은 눈썹은 0명. 부위 서술도 눈썹 147명이 "thin", 코 144명이 "small"
- 그래서 이 방법은 머리 모양·안경·모자와 그림체 통일을 맡고, 얼굴 닮음은 방법 ②·③이 맡는다.

## 폴더

```
├── pipeline/
│     character.py               핵심 함수 (사진 → 라벨 → 설명문 → 그림), 서버에서 import
│     run_vlm.py                 여러 장 라벨 추출 [GPU]
│     build_image_prompts.py     라벨 → 설명문
│     generate_images_openai.py  설명문 → 캐릭터 그림
├── config/
│     vlm_prompt.txt             VLM 질문 (라벨 37개 정의, JSON 형식)
│     styles/haru_s1.txt         하루동화 그림체 문장
│     manifest_example.csv       사진 목록 열 예시 (image, gender)
├── requirements.txt
└── README.md
```

데이터 폴더(`photos/`, `manifest/`, `out/`)는 업로드하지 않는다.

## 주의

- 아이 사진은 VLM을 돌리는 GPU 서버 안에서만 읽고, 밖으로 나가는 것은 텍스트 라벨뿐이다. 그림 AI에는 사진을 보내지 않는다.
- 이 레포에 아이 사진, 사진 목록, 라벨, VLM 출력, 생성 그림, API 키를 올리지 않는다.
- 결과 요약의 숫자는 실험 때 VLM이 성별(Male)까지 함께 답한 질문(속성 25개)으로 얻은 값이다. 서비스용 `config/vlm_prompt.txt`는 성별을 입력값으로 받기로 해서 Male을 뺐다.
- 그림 생성 시간은 147장에서 측정했다.

## 공개 모델 라이선스

- Qwen3-VL-8B-Instruct: Apache-2.0
- gpt-image-1.5: OpenAI API 이용 약관
- 라벨 출처: CelebA, CelebAMask-HQ (속성·부위 이름만 사용, 데이터는 쓰지 않음)
