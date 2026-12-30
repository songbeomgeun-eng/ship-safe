"""
serve_demo.py — 시연 모드를 웹 지도와 함께 실행한다. 옵션은 video_demo.py와 같다.

    python backend/serve_demo.py --script data/demo_detections.json
    → 브라우저에서 http://127.0.0.1:8000 을 연다
"""

from __future__ import annotations
import argparse

import uvicorn

import main
from live_demo import LiveDemo
from video_demo import add_arguments, prepare
from voice_guide import VoicePlayer


def run_server(argv=None) -> None:
    p = argparse.ArgumentParser(description="SHIP-SAFE 웹 시연")
    add_arguments(p)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    main.live = LiveDemo(prepare(p, a), main.publish_live, VoicePlayer() if a.voice else None)
    print(f"브라우저에서 http://127.0.0.1:{a.port} 을 여세요. 끝내려면 Ctrl+C")
    # 화재 해제까지 할 수 있는 화면이므로 이 컴퓨터에서만 접속되게 한다.
    uvicorn.run(main.app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    run_server()
