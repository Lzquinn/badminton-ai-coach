# test_scoring.py
import pytest
from badminton_trainer import score_action

def test_score_action_grip():
    """测试握拍类动作计分"""
    action = {"cat": "握拍与球感", "e": (140,170), "k": None, "sa": None}
    # 肘部在标准范围内
    assert score_action(155, 155, 0, 0, 0, action) == 100
    # 肘部不在标准范围内
    assert score_action(130, 155, 0, 0, 0, action) == 0

def test_score_action_footwork():
    """测试步伐类动作计分"""
    action = {"cat": "步伐体系", "e": None, "k": (120,145), "sa": None}
    # 膝盖在标准范围内
    assert score_action(0, 0, 0, 130, 130, action) == 100
    # 膝盖不在标准范围内
    assert score_action(0, 0, 0, 110, 130, action) == 0

def test_score_action_shot():
    """测试击球类动作计分"""
    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}
    # 所有角度都在标准范围内
    assert score_action(160, 160, 45, 155, 155, action) == 100
    # 肘部不在标准范围内
    assert score_action(130, 160, 45, 155, 155, action) == 0
    # 膝盖不在标准范围内
    assert score_action(160, 160, 45, 130, 155, action) == 0
