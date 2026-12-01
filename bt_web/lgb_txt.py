#!/usr/bin/env python3
"""纯 Python LightGBM 模型文本推理器（serv00 无 lightgbm 环境用）。

解析 LightGBM save_model() 导出的明文 .txt（v3/v4 格式），逐树遍历得到原始分，
sigmoid 后为该 seed 的概率，多 seed 取平均——与 paper_runner.predict_last 口径一致。

格式要点（以 paper_models/h15wd/models/m0.txt 为准，v4）：
  - 每棵树给出 split_feature / threshold / decision_type / left_child / right_child
    显式数组：child > 0 为内部节点下标，< 0 表示叶子（索引 = -child-1）；
  - decision_type：bit0=类别特征（本项目无），bit2(=2)=默认走左（NaN 方向）；
  - leaf_value 已含 shrinkage，直接求和，不再乘 shrinkage；
  - objective=binary sigmoid:1 → booster.predict 输出概率 = sigmoid(原始分)。
"""
from __future__ import annotations

import math
import struct
from pathlib import Path


def _f32(x: float) -> float:
    """模拟 numpy Float32 转换（paper_runner 在 predict 前 cast 到 Float32）。"""
    return struct.unpack("f", struct.pack("f", x))[0]


class _Tree:
    __slots__ = ("split", "thresh", "dleft", "left", "right", "leaf")

    def __init__(self, split, thresh, dleft, left, right, leaf):
        self.split = split      # list[int]   内部节点特征下标
        self.thresh = thresh    # list[float] 内部节点阈值
        self.dleft = dleft      # list[bool]  NaN/超界时默认走左
        self.left = left        # list[int]   左孩子（>0 内部, <0 叶 -1-idx）
        self.right = right      # list[int]
        self.leaf = leaf        # list[float]

    def raw(self, x: list) -> float:
        """单树输出原始分（x 已是 float32 化的特征值列表）。"""
        node = 0
        while True:
            v = x[self.split[node]]
            if v != v:  # NaN → 默认方向
                child = self.left[node] if self.dleft[node] else self.right[node]
            elif v <= self.thresh[node]:
                child = self.left[node]
            else:
                child = self.right[node]
            if child < 0:
                return self.leaf[-child - 1]
            node = child


class Booster:
    def __init__(self, model_str: str):
        self.trees: list[_Tree] = []
        self.nfeat = 0
        self._parse(model_str)

    @classmethod
    def from_file(cls, path) -> "Booster":
        return cls(Path(path).read_text(encoding="utf-8"))

    def _parse(self, s: str) -> None:
        sections = s.split("\nTree=")  # 第 0 段是全局头
        for sec in sections[1:]:
            kv: dict[str, str] = {}
            for line in sec.splitlines():
                if "=" in line:
                    k, _, v = line.partition("=")
                    kv[k.strip()] = v.strip()
                elif line.strip() == "shrinkage=1" or not line.strip():
                    pass
                if line.strip() == "" and kv:  # 树段以空行结束
                    break
            self.trees.append(self._parse_tree(kv))
        head = sections[0]
        for line in head.splitlines():
            if line.startswith("max_feature_idx="):
                self.nfeat = int(line.split("=")[1]) + 1
                break

    @staticmethod
    def _parse_tree(kv: dict) -> _Tree:
        n_leaves = int(kv["num_leaves"])
        n_int = n_leaves - 1
        split = [int(v) for v in kv["split_feature"].split()]
        thresh = [float(v) for v in kv["threshold"].split()]
        dts = [int(v) for v in kv["decision_type"].split()]
        dleft = [(d & 2) != 0 for d in dts]
        left = [int(v) for v in kv["left_child"].split()]
        right = [int(v) for v in kv["right_child"].split()]
        leaf = [float(v) for v in kv["leaf_value"].split()]
        assert len(split) == n_int and len(leaf) == n_leaves, "模型字段长度不符"
        return _Tree(split, thresh, dleft, left, right, leaf)

    def predict_one(self, feats: dict) -> float:
        """feats: 特征名 → 值。返回该 booster 的概率输出。"""
        x = [_f32(float(feats[i])) for i in range(self.nfeat)]
        raw = 0.0
        for t in self.trees:
            raw += t.raw(x)
        return 1.0 / (1.0 + math.exp(-raw))


class Ensemble:
    """多 seed 平均（对应 5 个 m{i}.txt 的 mean(predict)）。"""

    def __init__(self, model_paths: list):
        self.boosters = [Booster.from_file(p) for p in model_paths]

    def predict(self, feats: dict) -> float:
        ps = [b.predict_one(feats) for b in self.boosters]
        return sum(ps) / len(ps)
