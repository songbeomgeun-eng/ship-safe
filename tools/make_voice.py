"""
make_voice.py — 음성 안내에 쓰는 구문 WAV를 만든다. 윈도우 내장 음성을 쓰며 인터넷이 필요 없다.

    python tools/make_voice.py            # 없는 파일만 만든다
    python tools/make_voice.py --force    # 모두 다시 만든다

사람이 녹음한 파일로 바꾸려면 assets/voice/<언어>/<구문 키>.wav를 같은 형식(22050Hz, 16비트, 모노)으로 덮어쓴다.
만든 파일은 라즈베리파이로 폴더째 복사해 쓴다. 내장 음성으로 만든 파일의 재배포 조건을 확인하지 않았으므로 커밋하지 않는다.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from voice_guide import LANGUAGES, PHRASES, VOICE_DIR  # noqa: E402

CULTURE = {"ko": "ko-KR", "en": "en-US"}

POWERSHELL = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$jobs = Get-Content -Raw -Encoding UTF8 -LiteralPath $env:SHIPSAFE_VOICE_JOBS | ConvertFrom-Json
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($j in $jobs) {
  $v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $j.culture } | Select-Object -First 1
  if (-not $v) { throw "No installed voice for $($j.culture)" }
  $s.SelectVoice($v.VoiceInfo.Name)
  $s.SetOutputToWaveFile($j.path, $fmt)
  $s.Speak($j.text)
}
$s.SetOutputToNull()
"""


def trim_silence(path: str, threshold: int = 300, margin_s: float = 0.05) -> None:
    """앞뒤 무음을 잘라낸다. 그대로 이어 붙이면 구문 사이가 1초 가까이 비어 안내가 길어진다."""
    with wave.open(path, "rb") as r:
        params, data = r.getparams(), np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16)
    loud = np.flatnonzero(np.abs(data.astype(np.int32)) > threshold)
    if len(loud) == 0:
        raise RuntimeError(f"소리가 없는 음성 파일입니다: {path}")
    margin = int(margin_s * params.framerate)
    with wave.open(path, "wb") as w:
        w.setparams(params)
        w.writeframes(data[max(0, loud[0] - margin):loud[-1] + margin].tobytes())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="구문 음성 파일 생성 (윈도우)")
    p.add_argument("--out", type=Path, default=VOICE_DIR)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if os.name != "nt":
        p.error("윈도우에서 실행하세요. 다른 환경에서는 만들어진 파일을 복사해 씁니다")
    jobs = [{"path": str((a.out / lang / f"{key}.wav").resolve()), "culture": CULTURE[lang], "text": text[lang]}
            for lang in LANGUAGES for key, text in PHRASES.items()
            if a.force or not (a.out / lang / f"{key}.wav").exists()]
    for lang in LANGUAGES:
        (a.out / lang).mkdir(parents=True, exist_ok=True)
    if jobs:
        with tempfile.TemporaryDirectory() as tmp:
            job_file = Path(tmp) / "jobs.json"
            job_file.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", POWERSHELL],
                           env={**os.environ, "SHIPSAFE_VOICE_JOBS": str(job_file)}, check=True)
        for job in jobs:
            trim_silence(job["path"])
    print(f"음성 파일 {len(jobs)}개 생성: {a.out}")


if __name__ == "__main__":
    main()
