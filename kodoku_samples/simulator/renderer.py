"""OpenCVによる戦場表示。描画時だけロードする。"""

import cv2
import numpy as np

from simulator.engine import SimpleBattlefieldSimulator

WINDOW = "SimpleBattleFieldViewer"
_window_open = False
SCALE = 256
MARGIN = 10


def show(sim: SimpleBattlefieldSimulator, delay_ms: int) -> bool:
    """現在の盤面を描画する。q が押されたら False を返す。"""
    width, height = int(sim.depth * SCALE), int(sim.width * SCALE)
    image = np.full((height + 2 * MARGIN, width + 2 * MARGIN, 3), 255, dtype=np.uint8)
    cv2.rectangle(
        image, (MARGIN, MARGIN), (width + MARGIN, height + MARGIN), (0, 0, 0), 2
    )
    if sim.uses_defense_line:
        line = int(sim.def_line * SCALE) + MARGIN
        cv2.line(image, (line, MARGIN), (line, height + MARGIN), (255, 0, 0), 2)
    for units, channel in ((sim.atk_units, 2), (sim.def_units, 0)):
        for unit in units:
            center = (
                int(unit.pos[0] * SCALE) + MARGIN,
                int(unit.pos[1] * SCALE) + MARGIN,
            )
            color = [0, 0, 0]
            color[channel] = int(255 * unit.hp / unit.max_hp)
            cv2.circle(image, center, int(unit.range * SCALE), color, 2)
            cv2.drawMarker(image, center, color, markerSize=15)
    global _window_open
    cv2.imshow(WINDOW, image)
    _window_open = True
    return cv2.waitKey(delay_ms) & 0xFF != ord("q")


def close() -> None:
    """この描画処理が使用するウィンドウを閉じる。"""
    global _window_open
    # 複数の環境が同じウィンドウを共有するため、二重に閉じない。
    if _window_open:
        cv2.destroyWindow(WINDOW)
        _window_open = False
