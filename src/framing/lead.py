"""主角選擇（Stage II 實驗，預設關閉：framing.lead_enabled）。

台上一兩個人在跳、其他人靜止陪襯時，把畫面收到「動得明顯比別人多的人」身上。

- 動作能量：每次新偵測，同一 track 與約 lead_lag_s 秒前那次偵測都可見的關鍵點平均位移
  ÷ 人物框高 ÷ 時間差（單位：身高 / 秒），取最近 lead_window_s 秒的平均。
  不用相鄰兩次偵測：關鍵點每次會抖幾個像素，逐次相減時抖動比真正的動作還大。
- 分數：每個人 ratio = E_i / (其他人能量的中位數 + lead_min_energy)。兩個人時就是對方的能量；
  獨舞 + 靜止陪襯時中位數落在陪襯者身上，雙人舞也一樣。只有一個有效人物時不選主角。
- 每個人各自有遲滯：ratio ≥ lead_ratio_on 且 E_i ≥ lead_min_energy 連續 lead_on_s 秒 → 成為主角；
  ratio < lead_ratio_off 連續 lead_off_s 秒、且已當了至少 lead_min_hold_s 秒 → 退出；
  沒出現在這次偵測 → 立刻退出。換主角 = 新的人進來、舊的人退出，不需要另外的規則。
- 主角人數為 1 ～ lead_max_group 且少於全部人數時，運鏡只框主角；否則框全體。
  框全體的期間主角的「已當秒數」歸零：min_hold 只算真的被框的時間。
- 時間是累加 dt 得到的，比較秒數門檻時留 EPS 容差（30 次 1/30 相加 = 0.99999…）。
- 非有限值（NaN / inf）的關鍵點不參與位移；能量樣本非有限時丟掉，不會汙染別人的中位數。
- 姿態線索（lead_posture，預設關；「敏感版」用）：有效人物 ≥ 3 且只有 1 ～ lead_max_group 人「站著」
  （框高 ≥ 最高框 × lead_stand_ratio）時，站著的人也算條件成立，不需要動得比別人多。
  補的是「獨舞者站著幾乎不動、陪襯者蹲著在動」的情況。退出時兩個條件都不成立才開始計時。
  關閉時程式路徑與原本完全相同。
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..datatypes import Person

EPS = 1e-6     # 秒；累加浮點誤差的容差


class LeadSelector:
    def __init__(self, cfg):
        self.cfg = cfg
        self._hist: dict[int, deque] = {}                              # id → deque[(t, keypoints, visible)]
        self._samples: dict[int, deque[tuple[float, float]]] = {}     # id → (t, energy)
        self._t = 0.0
        self.energy: dict[int, float] = {}
        self.ratio: dict[int, float] = {}
        self._on: dict[int, float] = {}       # 非主角：條件成立累積秒數
        self._lead: dict[int, list[float]] = {}   # 主角：[已當秒數, 條件不成立累積秒數]
        self.lead_ids: tuple[int, ...] = ()
        self.standing: tuple[int, ...] = ()   # 姿態線索成立的人（lead_posture 關閉時永遠為空）

    # ---------- 姿態線索 ----------
    def _posture(self, persons: list[Person]) -> tuple[int, ...]:
        c = self.cfg
        if not getattr(c, "lead_posture", False):
            return ()
        ps = [p for p in persons if p.track_id >= 0]
        if len(ps) < 3:
            return ()
        h = {p.track_id: float(p.bbox[3] - p.bbox[1]) for p in ps}
        if not all(np.isfinite(v) for v in h.values()):
            return ()
        top = max(h.values())
        stand = tuple(sorted(t for t, v in h.items() if v >= c.lead_stand_ratio * top))
        return stand if len(stand) <= c.lead_max_group else ()

    # ---------- 動作能量 ----------
    def _update_energy(self, persons: list[Person], dt: float) -> None:
        self._t += dt
        lag = self.cfg.lead_lag_s
        seen = set()
        for p in persons:
            tid = p.track_id
            if tid < 0:
                continue
            seen.add(tid)
            vis = p.visible() & np.isfinite(p.keypoints).all(1)
            hist = self._hist.setdefault(tid, deque())
            ref = None
            while hist and hist[0][0] <= self._t - lag + EPS:
                ref = hist.popleft()
            if ref is not None:
                hist.appendleft(ref)                  # 保留作為下一次的參考
                both = vis & ref[2]
                span = self._t - ref[0]
                bh = float(p.bbox[3] - p.bbox[1])
                if both.any() and span > 0 and np.isfinite(bh):
                    disp = np.linalg.norm(p.keypoints[both] - ref[1][both], axis=1).mean()
                    e = float(disp / max(bh, 1.0) / span)
                    if np.isfinite(e):
                        self._samples.setdefault(tid, deque()).append((self._t, e))
            hist.append((self._t, p.keypoints.copy(), vis))
        for tid in list(self._hist):
            if tid not in seen:                       # 沒出現在這次偵測：重新累積
                self._hist.pop(tid, None)
                self._samples.pop(tid, None)
        self.energy = {}
        for tid, dq in self._samples.items():
            while dq and dq[0][0] <= self._t - self.cfg.lead_window_s + EPS:
                dq.popleft()
            if dq:
                self.energy[tid] = float(np.mean([e for _, e in dq]))

    # ---------- 每個人的遲滯 ----------
    def update(self, persons: list[Person], dt: float) -> tuple[int, ...]:
        """persons：這一次新偵測的有效人物；dt：距上次新偵測的秒數。回傳主角 track_id（可能為空）。"""
        c = self.cfg
        self._update_energy(persons, dt)
        ids = sorted({p.track_id for p in persons if p.track_id >= 0})
        if len(ids) < 2:                              # 單人（或沒人）：不需要主角
            self._on.clear()
            self._lead.clear()
            self.ratio = {}
            self.standing = ()
            self.lead_ids = ()
            return self.lead_ids
        self.standing = self._posture(persons)

        e = {t: self.energy.get(t, 0.0) for t in ids}
        self.ratio = {t: e[t] / (float(np.median([e[o] for o in ids if o != t])) + c.lead_min_energy)
                      for t in ids}
        for t in list(self._lead):
            if t not in e:
                del self._lead[t]                     # 主角消失 → 立刻退出
        for t in list(self._on):
            if t not in e:
                del self._on[t]
        for t in ids:
            posed = t in self.standing
            hot = (self.ratio[t] >= c.lead_ratio_on and e[t] >= c.lead_min_energy) or posed
            if t in self._lead:
                st = self._lead[t]
                st[0] += dt
                st[1] = st[1] + dt if (self.ratio[t] < c.lead_ratio_off and not posed) else 0.0
                if st[1] >= c.lead_off_s - EPS and st[0] >= c.lead_min_hold_s - EPS:
                    del self._lead[t]
            else:
                self._on[t] = self._on.get(t, 0.0) + dt if hot else 0.0
                if self._on[t] >= c.lead_on_s - EPS:
                    del self._on[t]
                    self._lead[t] = [0.0, 0.0]
        leads = sorted(self._lead, key=lambda t: -e[t])
        self.lead_ids = tuple(leads) if 0 < len(leads) <= c.lead_max_group and len(leads) < len(ids) else ()
        if not self.lead_ids:
            for st in self._lead.values():            # 框全體時不累積已當秒數
                st[0] = 0.0
        return self.lead_ids

    def reset(self) -> None:
        self.__init__(self.cfg)
