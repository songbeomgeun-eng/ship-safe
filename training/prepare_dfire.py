"""
prepare_dfire.py — 내려받은 D-Fire 데이터셋을 검사하고 학습 설정(data.yaml)을 만든다.

    python training/prepare_dfire.py --source <D-Fire 폴더> --out training/dfire

원본 파일은 옮기거나 고치지 않는다. 폴더는 다음 형태여야 한다 (val이 없으면 train의 10%를 떼어 쓴다).
    <D-Fire 폴더>/train/images, train/labels, test/images, test/labels, (val/images, val/labels)

데이터 출처: https://github.com/gaiasd/DFireDataset (일부 이미지는 원 제공처의 조건을 따른다)
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import argparse
import json
import random

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VAL_NAMES = ("val", "valid", "validation")
# D-Fire README의 상자 수. 화재가 연기보다 많다는 점으로 클래스 번호가 뒤바뀌지 않았는지 확인한다.
OFFICIAL_BOXES = {"fire": 14692, "smoke": 11865}


def label_path(image: Path) -> Path:
    return image.parent.parent / "labels" / (image.stem + ".txt")


def list_images(split_dir: Path) -> list[Path]:
    return sorted(p for p in (split_dir / "images").glob("*") if p.suffix.lower() in IMAGE_EXT)


def check_labels(images: list[Path], class_count: int) -> tuple[Counter, int]:
    """라벨을 모두 읽어 클래스별 상자 수와 배경(상자 없는) 이미지 수를 센다. 잘못된 줄이 있으면 멈춘다."""
    boxes, background, errors = Counter(), 0, []
    for img in images:
        path = label_path(img)
        if not path.exists():
            errors.append(f"라벨 파일 없음: {path}")
            continue
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        background += not lines
        for no, line in enumerate(lines, 1):
            try:
                cls, *xywh = line.split()
                values = [float(v) for v in xywh]
                ok = 0 <= int(cls) < class_count and len(values) == 4 and all(0 <= v <= 1 for v in values)
            except ValueError:
                ok = False
            if ok:
                boxes[int(cls)] += 1
            else:
                errors.append(f"잘못된 라벨: {path}:{no}: {line}")
    if errors:
        raise SystemExit(f"라벨 오류 {len(errors)}건\n" + "\n".join(errors[:10]))
    return boxes, background


def check_class_order(total: Counter, names: list[str]) -> str:
    """클래스 번호가 맞는지 공식 상자 수와 비교한다. 뒤바뀌면 화재와 연기를 거꾸로 배우게 된다."""
    by_name = {n: total[i] for i, n in enumerate(names)}
    if sum(total.values()) < 0.9 * sum(OFFICIAL_BOXES.values()):
        return "확인 불가: 데이터가 일부뿐입니다. 라벨 몇 장을 눈으로 확인하세요."
    if (by_name["fire"] > by_name["smoke"]) != (OFFICIAL_BOXES["fire"] > OFFICIAL_BOXES["smoke"]):
        raise SystemExit(f"클래스 번호가 뒤바뀐 것 같습니다: {by_name}, 공식 {OFFICIAL_BOXES}. --names 순서를 바꿔 보세요.")
    return "공식 상자 수와 대소 관계 일치"


def prepare(source: Path, out: Path, names: list[str], val_ratio: float = 0.1, seed: int = 2027) -> dict:
    if sorted(names) != ["fire", "smoke"]:
        raise SystemExit("--names는 fire와 smoke를 한 번씩 포함해야 합니다")
    splits = {"train": list_images(source / "train"), "test": list_images(source / "test")}
    val_dir = next((source / n for n in VAL_NAMES if (source / n / "images").is_dir()), None)
    if val_dir:
        splits["val"] = list_images(val_dir)
    else:
        # 시험 데이터는 최종 평가에만 써야 하므로 검증용은 train에서 뗀다.
        shuffled = splits["train"][:]
        random.Random(seed).shuffle(shuffled)
        n = round(len(shuffled) * val_ratio)
        splits["val"], splits["train"] = sorted(shuffled[:n]), sorted(shuffled[n:])
    empty = [k for k, v in splits.items() if not v]
    if empty:
        raise SystemExit(f"이미지가 없습니다: {empty}. --source 폴더 구조를 확인하세요: {source}")

    report, total = {}, Counter()
    for split, images in splits.items():
        boxes, background = check_labels(images, len(names))
        total += boxes
        report[split] = {"images": len(images), "background": background,
                         **{f"{n}_boxes": boxes[i] for i, n in enumerate(names)}}
    report["class_order"] = check_class_order(total, names)

    out.mkdir(parents=True, exist_ok=True)
    for split, images in splits.items():
        (out / f"{split}.txt").write_text("\n".join(p.resolve().as_posix() for p in images) + "\n", encoding="utf-8")
    # JSON 문자열 표기는 YAML에서도 유효하므로 한글·공백 경로가 안전하다.
    yaml = [f"path: {json.dumps(out.resolve().as_posix(), ensure_ascii=False)}",
            "train: train.txt", "val: val.txt", "test: test.txt", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="D-Fire 검사 및 학습 설정 생성")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("training/dfire"))
    p.add_argument("--names", default="smoke,fire", help="클래스 0번, 1번의 이름 (README에 없어 개수로 검사한다)")
    p.add_argument("--val-ratio", type=float, default=0.1)
    a = p.parse_args(argv)
    report = prepare(a.source, a.out, [n.strip() for n in a.names.split(",")], a.val_ratio)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"작성: {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
