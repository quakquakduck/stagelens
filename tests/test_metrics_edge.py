import numpy as np

from src.utils.metrics import edge_tight

from .helpers import H, W, make_person


def test_edge_tight_side_and_bottom():
    p = make_person(500, 300, 400)                     # bbox x ≈ 431–569, y 300–700
    assert edge_tight([p], (300, 100, 1100, 550), W, H) == (False, True)    # 腳超出下緣，但左右有空間
    crop = (440, 200, 1240, 650)                       # 左邊切到人物框、腳超出下緣
    side, bottom = edge_tight([p], crop, W, H)
    assert side and bottom
    assert edge_tight([p], (200, 200, 1000, 750), W, H) == (False, False)


def test_edge_tight_ignores_frame_border_and_outside_people():
    p = make_person(30, 300, 400)
    assert edge_tight([p], (0, 0, 960, 1080), W, H) == (False, False)        # 裁切框已貼原畫面左邊、下邊
    far = make_person(1500, 300, 400)
    assert edge_tight([far], (0, 100, 900, 606), W, H) == (False, False)     # 完全在框外
