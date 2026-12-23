"""実ウィンドウを開かずに描画と終了を検証する。"""

from unittest.mock import Mock

from kodoku.env import SimpleBattlefieldEnv
from simulator import renderer


def test_shared_window_closed_once(monkeypatch):
    cv2 = Mock()
    cv2.waitKey.side_effect = [-1, ord("q")]
    monkeypatch.setattr(renderer, "cv2", cv2)
    envs = [SimpleBattlefieldEnv({}) for _ in range(2)]
    for env in envs:
        env.reset(seed=1)
        env.render()
    for env in envs:
        env.close()
    assert cv2.imshow.call_count == 2
    cv2.destroyWindow.assert_called_once_with(renderer.WINDOW)
