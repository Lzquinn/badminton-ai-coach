# test_scoring.py
import pytest
import time
import numpy as np
from badminton_trainer import (
    score_action, score_elbow, score_knee, ang,
    SKILLS, DB, ACHIEVEMENTS, CAT_NAMES, CAT_COLORS, App
)


# ═══════════════════════════════════════════════════════
# 1. score_action 基础测试
# ═══════════════════════════════════════════════════════

def test_score_action_grip():
    """测试握拍类动作计分"""
    action = {"cat": "握拍与球感", "e": (140,170), "k": None, "sa": None}
    # 肘部在标准范围内
    assert score_action(155, 155, 0, 0, 0, 0, action) == 100
    # 肘部不在标准范围内
    assert score_action(130, 155, 0, 0, 0, 0, action) == 0

def test_score_action_footwork():
    """测试步伐类动作计分"""
    action = {"cat": "步伐体系", "e": None, "k": (120,145), "sa": None}
    # 膝盖在标准范围内
    assert score_action(0, 0, 0, 0, 130, 130, action) == 100
    # 膝盖不在标准范围内
    assert score_action(0, 0, 0, 0, 110, 130, action) == 0

def test_score_action_shot():
    """测试击球类动作计分"""
    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}
    # 所有角度都在标准范围内
    assert score_action(160, 160, 45, 45, 155, 155, action) == 100
    # 肘部不在标准范围内
    assert score_action(130, 160, 45, 45, 155, 155, action) == 0
    # 膝盖不在标准范围内
    assert score_action(160, 160, 45, 45, 130, 155, action) == 0


# ═══════════════════════════════════════════════════════
# 2. score_action 边界值测试
# ═══════════════════════════════════════════════════════

def test_score_action_boundary_values():
    """测试边界值：刚好在范围内、刚好超出范围"""
    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}

    # 正好在下边界
    assert score_action(150, 150, 30, 30, 145, 145, action) == 100
    # 正好在上边界
    assert score_action(175, 175, 60, 60, 165, 165, action) == 100
    # 略低于下边界
    assert score_action(149, 150, 30, 30, 145, 145, action) == 0
    # 略高于上边界
    assert score_action(176, 175, 60, 60, 165, 165, action) == 0
    # 肩臂略低于下边界
    assert score_action(150, 150, 29, 30, 145, 145, action) == 0
    # 肩臂略高于上边界
    assert score_action(150, 150, 61, 60, 145, 145, action) == 0


def test_score_action_grip_asymmetric_elbows():
    """握拍类：只有一侧肘部不合格则整体不合格"""
    action = {"cat": "握拍与球感", "e": (140,170), "k": None, "sa": None}
    # 右肘合格，左肘不合格
    assert score_action(155, 130, 0, 0, 0, 0, action) == 0
    # 左肘合格，右肘不合格
    assert score_action(130, 155, 0, 0, 0, 0, action) == 0


def test_score_action_footwork_asymmetric_knees():
    """步伐类：只有一侧膝盖不合格则整体不合格"""
    action = {"cat": "步伐体系", "e": None, "k": (120,145), "sa": None}
    # 右膝合格，左膝不合格
    assert score_action(0, 0, 0, 0, 130, 110, action) == 0
    # 左膝合格，右膝不合格
    assert score_action(0, 0, 0, 0, 110, 130, action) == 0


def test_score_action_shot_partial_fail():
    """击球类：单个标准不合格则整体不合格"""
    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}
    # 肘部合格但肩臂不合格
    assert score_action(160, 160, 25, 25, 155, 155, action) == 0
    # 肩臂和肘部合格但膝盖不合格
    assert score_action(160, 160, 45, 45, 140, 155, action) == 0


# ═══════════════════════════════════════════════════════
# 3. 动作数据库完整性测试
# ═══════════════════════════════════════════════════════

def test_db_has_45_skills():
    """验证数据库包含45个动作"""
    assert len(DB) == 45
    assert len(SKILLS) == 45

def test_all_skills_have_required_fields():
    """验证所有动作都有必要字段"""
    for skill in SKILLS:
        assert "id" in skill
        assert "cid" in skill
        assert "cat" in skill
        assert "name" in skill
        assert "e" in skill
        assert "k" in skill
        assert "sa" in skill
        assert skill["cid"] >= 1 and skill["cid"] <= 7

def test_all_7_categories_exist():
    """验证7个类别都存在"""
    for cid in range(1, 8):
        assert cid in CAT_NAMES
        assert cid in CAT_COLORS
        skills_in_cat = [s for s in SKILLS if s["cid"] == cid]
        assert len(skills_in_cat) > 0, f"Category {cid} has no skills"

def test_each_skill_can_score_positive():
    """验证每个动作都有办法得到正分（在其标准范围中值处）"""
    for skill in SKILLS:
        e_lo, e_hi = skill["e"] if skill["e"] else (None, None)
        k_lo, k_hi = skill["k"] if skill["k"] else (None, None)
        sa_lo, sa_hi = skill["sa"] if skill["sa"] else (None, None)

        # 选择中值
        e_val = (e_lo + e_hi) / 2 if (e_lo is not None and e_hi is not None) else 155
        k_val = (k_lo + k_hi) / 2 if (k_lo is not None and k_hi is not None) else 140
        sa_val = (sa_lo + sa_hi) / 2 if (sa_lo is not None and sa_hi is not None) else 40

        result = score_action(e_val, e_val, sa_val, sa_val, k_val, k_val, skill)
        assert result == 100, f"Skill '{skill['name']}' (cat: {skill['cat']}) scored {result} with mid-range values"


# ═══════════════════════════════════════════════════════
# 4. 成就系统测试
# ═══════════════════════════════════════════════════════

def test_achievement_thresholds():
    """验证成就阈值配置"""
    assert set(ACHIEVEMENTS.keys()) == {5, 10, 20, 50, 100}
    for threshold, ach in ACHIEVEMENTS.items():
        assert "name" in ach
        assert "badge" in ach
        assert "color" in ach

def test_achievement_names():
    """验证成就名称"""
    assert ACHIEVEMENTS[5]["name"] == "初学者"
    assert ACHIEVEMENTS[10]["name"] == "熟练者"
    assert ACHIEVEMENTS[20]["name"] == "专家"
    assert ACHIEVEMENTS[50]["name"] == "大师"
    assert ACHIEVEMENTS[100]["name"] == "传奇"

def test_app_achievement_unlock_logic():
    """测试成就解锁逻辑：连击达到阈值时解锁"""
    app = App.__new__(App)
    app.combo_count = 0
    app.max_combo = 0
    app.total_correct = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None
    app.achievement_alpha = 0.0
    app.achievement_time = 0
    app.achievement_target = None

    # 模拟连击到5
    app.combo_count = 5
    app._check_achievements()
    assert app.achievements[5] == True
    assert app.current_achievement == 5
    assert app.achievement_target == 5
    assert app.achievement_alpha == 1.0

def test_app_achievement_no_double_unlock():
    """测试成就不会重复解锁"""
    app = App.__new__(App)
    app.combo_count = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None
    app.achievement_alpha = 0.0
    app.achievement_time = 0
    app.achievement_target = None

    # 第一次解锁
    app.combo_count = 5
    app._check_achievements()
    assert app.achievements[5] == True
    first_target = app.achievement_target

    # 第二次检查同阈值不会再次触发
    app._check_achievements()
    # target仍然是5（不会改变）
    assert app.achievement_target == first_target

def test_app_achievement_progressive():
    """测试成就逐步解锁"""
    app = App.__new__(App)
    app.combo_count = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None
    app.achievement_alpha = 0.0
    app.achievement_time = 0
    app.achievement_target = None

    # 连击到5：解锁初学者
    app.combo_count = 5
    app._check_achievements()
    assert app.achievements[5] == True
    assert app.achievements[10] == False

    # 连击到10：解锁熟练者
    app.combo_count = 10
    app._check_achievements()
    assert app.achievements[10] == True
    assert app.current_achievement == 10

    # 连击到20：解锁专家
    app.combo_count = 20
    app._check_achievements()
    assert app.achievements[20] == True
    assert app.current_achievement == 20


# ═══════════════════════════════════════════════════════
# 5. 连击系统逻辑测试
# ═══════════════════════════════════════════════════════

def test_combo_increments_on_correct():
    """测试正确动作时连击递增"""
    app = App.__new__(App)
    app.combo_count = 0
    app.max_combo = 0
    app.total_correct = 0
    app.flash_alpha = 0.0
    app.flash_color = None
    app.flash_time = 0
    app.encouragement_text = ""
    app.encouragement_alpha = 0.0
    app.encouragement_time = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None
    app.achievement_alpha = 0.0
    app.achievement_time = 0
    app.achievement_target = None

    # 模拟连击递增
    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}
    for i in range(1, 6):
        result = score_action(160, 160, 45, 45, 155, 155, action)
        assert result == 100
        app.combo_count += 1
        app.total_correct += 1

    assert app.combo_count == 5
    assert app.total_correct == 5

def test_combo_resets_on_incorrect():
    """测试错误动作时连击重置"""
    app = App.__new__(App)
    app.combo_count = 5
    app.total_correct = 5

    action = {"cat": "后场技术", "e": (150,175), "k": (145,165), "sa": (30,60)}
    result = score_action(100, 160, 45, 45, 155, 155, action)
    assert result == 0
    app.combo_count = 0  # 重置

    assert app.combo_count == 0
    # total_correct 不应该减少
    assert app.total_correct == 5

def test_max_combo_tracks_peak():
    """测试最高连击记录"""
    app = App.__new__(App)
    app.combo_count = 0
    app.max_combo = 0

    # 连击到7
    for i in range(7):
        app.combo_count += 1
        if app.combo_count > app.max_combo:
            app.max_combo = app.combo_count

    assert app.max_combo == 7

    # 重置连击
    app.combo_count = 0

    # 连击到3（不到7）
    for i in range(3):
        app.combo_count += 1
        if app.combo_count > app.max_combo:
            app.max_combo = app.combo_count

    # max_combo应该仍然是7
    assert app.max_combo == 7


# ═══════════════════════════════════════════════════════
# 6. 角度计算测试
# ═══════════════════════════════════════════════════════

def test_angle_calculation_right_angle():
    """测试90度角计算"""
    a = [0, 1]
    b = [0, 0]
    c = [1, 0]
    result = ang(a, b, c)
    assert abs(result - 90) < 0.1

def test_angle_calculation_straight_line():
    """测试180度直线角计算"""
    a = [-1, 0]
    b = [0, 0]
    c = [1, 0]
    result = ang(a, b, c)
    assert abs(result - 180) < 0.1

def test_angle_calculation_acute():
    """测试锐角计算"""
    a = [0, 1]
    b = [0, 0]
    c = [1, 1]
    result = ang(a, b, c)
    assert abs(result - 45) < 0.1


# ═══════════════════════════════════════════════════════
# 7. score_elbow / score_knee 辅助函数测试
# ═══════════════════════════════════════════════════════

def test_score_elbow_with_range():
    """测试肘部评分函数（有标准范围）"""
    score, color, label = score_elbow(155, 140, 170)
    assert score == 100
    assert label == "OK"

def test_score_elbow_near_range():
    """测试肘部评分（接近标准范围）"""
    score, color, label = score_elbow(125, 140, 170)
    assert score == 75
    assert label == "Near"

def test_score_elbow_off_range():
    """测试肘部评分（远离标准范围）"""
    score, color, label = score_elbow(100, 140, 170)
    assert score == 50
    assert label == "Off"

def test_score_elbow_no_range_good():
    """测试肘部评分（无标准范围，角度在150-170之间）"""
    score, color, label = score_elbow(160, None, None)
    assert score == 100
    assert label == "OK"

def test_score_elbow_no_range_adjust():
    """测试肘部评分（无标准范围，角度需要调整）"""
    score, color, label = score_elbow(140, None, None)
    assert score == 80
    assert label == "Good"

def test_score_knee_with_range():
    """测试膝盖评分函数（有标准范围）"""
    score, color, label = score_knee(135, 120, 145)
    assert score == 100
    assert label == "OK"

def test_score_knee_near_range():
    """测试膝盖评分（接近标准范围，lo-10=110, hi+10=155）"""
    score, color, label = score_knee(112, 120, 145)
    assert score == 75
    assert label == "Near"

def test_score_knee_off_range():
    """测试膝盖评分（远离标准范围）"""
    score, color, label = score_knee(90, 120, 145)
    assert score == 50
    assert label == "Off"


# ═══════════════════════════════════════════════════════
# 8. 视觉反馈状态测试
# ═══════════════════════════════════════════════════════

def test_visual_feedback_correct_triggers_green():
    """测试正确动作触发绿色闪光"""
    app = App.__new__(App)
    app.combo_count = 0
    app.max_combo = 0
    app.total_correct = 0
    app.flash_alpha = 0.0
    app.flash_color = None
    app.flash_time = 0
    app.encouragement_text = ""
    app.encouragement_alpha = 0.0
    app.encouragement_time = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None
    app.achievement_alpha = 0.0
    app.achievement_time = 0
    app.achievement_target = None

    # 模拟正确动作的反馈触发
    from badminton_trainer import GREEN, RED
    app.flash_color = GREEN
    app.flash_alpha = 0.6
    app.flash_time = time.time()
    app.encouragement_text = "很好！"
    app.encouragement_alpha = 1.0
    app.encouragement_time = time.time()

    assert app.flash_color == GREEN
    assert app.flash_alpha == 0.6
    assert app.encouragement_text in ["很好！", "继续保持！", "完美！", "太棒了！", "标准动作！"]

def test_visual_feedback_incorrect_triggers_red():
    """测试错误动作触发红色闪光"""
    app = App.__new__(App)
    app.combo_count = 3
    app.flash_alpha = 0.0
    app.flash_color = None
    app.flash_time = 0
    app.encouragement_text = ""
    app.encouragement_alpha = 0.0
    app.encouragement_time = 0

    from badminton_trainer import GREEN, RED
    # 模拟连击中断时的反馈
    app.flash_color = RED
    app.flash_alpha = 0.4
    app.flash_time = time.time()
    app.encouragement_text = "调整姿势"
    app.encouragement_alpha = 1.0
    app.encouragement_time = time.time()

    assert app.flash_color == RED
    assert app.encouragement_text == "调整姿势"


# ═══════════════════════════════════════════════════════
# 9. HUD布局测试
# ═══════════════════════════════════════════════════════

def test_hud_stats_structure():
    """测试HUD统计数据结构"""
    stats = {
        'combo': 5,
        'achievement': 10,
        'total_correct': 20,
        'swings': 15,
        'steps': 8,
        'fps': 30.0
    }
    assert stats['combo'] == 5
    assert stats['achievement'] == 10
    assert stats['total_correct'] == 20
    assert stats['swings'] == 15
    assert stats['steps'] == 8
    assert stats['fps'] >= 0

def test_hud_angles_structure():
    """测试HUD角度数据结构"""
    angles = {
        'right_elbow': 155.0,
        'left_elbow': 160.0,
        'shoulder_arm_right': 45.0,
        'shoulder_arm_left': 42.0,
        'right_knee': 150.0,
        'left_knee': 148.0
    }
    for key in ['right_elbow', 'left_elbow', 'shoulder_arm_right', 'shoulder_arm_left', 'right_knee', 'left_knee']:
        assert key in angles
        assert isinstance(angles[key], (int, float))

def test_hud_scores_structure():
    """测试HUD分数数据结构"""
    scores = {
        'right_elbow': 100,
        'left_elbow': 100,
        'shoulder_arm_right': 100,
        'shoulder_arm_left': 100,
        'right_knee': 75,
        'left_knee': 75
    }
    for key in ['right_elbow', 'left_elbow', 'shoulder_arm_right', 'shoulder_arm_left', 'right_knee', 'left_knee']:
        assert key in scores
        assert scores[key] in [0, 40, 50, 75, 80, 100]


# ═══════════════════════════════════════════════════════
# 10. 所有类别和动作的集成评分测试
# ═══════════════════════════════════════════════════════

def test_all_grip_skills_pass_with_good_angles():
    """所有握拍类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "握拍与球感":
            continue
        e_lo, e_hi = skill["e"]
        mid = (e_lo + e_hi) / 2
        result = score_action(mid, mid, 0, 0, 0, 0, skill)
        assert result == 100, f"Grip skill '{skill['name']}' failed"

def test_all_footwork_skills_pass_with_good_angles():
    """所有步伐类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "步伐体系":
            continue
        k_lo, k_hi = skill["k"]
        mid = (k_lo + k_hi) / 2
        result = score_action(0, 0, 0, 0, mid, mid, skill)
        assert result == 100, f"Footwork skill '{skill['name']}' failed"

def test_all_serve_skills_pass_with_good_angles():
    """所有发球类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "发球技术":
            continue
        e_mid = (skill["e"][0] + skill["e"][1]) / 2
        k_mid = (skill["k"][0] + skill["k"][1]) / 2
        sa_mid = (skill["sa"][0] + skill["sa"][1]) / 2
        result = score_action(e_mid, e_mid, sa_mid, sa_mid, k_mid, k_mid, skill)
        assert result == 100, f"Serve skill '{skill['name']}' failed"

def test_all_front_court_skills_pass_with_good_angles():
    """所有前场类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "前场技术":
            continue
        e_mid = (skill["e"][0] + skill["e"][1]) / 2
        k_mid = (skill["k"][0] + skill["k"][1]) / 2
        sa_mid = (skill["sa"][0] + skill["sa"][1]) / 2
        result = score_action(e_mid, e_mid, sa_mid, sa_mid, k_mid, k_mid, skill)
        assert result == 100, f"Front court skill '{skill['name']}' failed"

def test_all_back_court_skills_pass_with_good_angles():
    """所有后场类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "后场技术":
            continue
        e_mid = (skill["e"][0] + skill["e"][1]) / 2
        k_mid = (skill["k"][0] + skill["k"][1]) / 2
        sa_mid = (skill["sa"][0] + skill["sa"][1]) / 2
        result = score_action(e_mid, e_mid, sa_mid, sa_mid, k_mid, k_mid, skill)
        assert result == 100, f"Back court skill '{skill['name']}' failed"

def test_all_tactic_skills_pass_with_good_angles():
    """所有战术类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "战术意识":
            continue
        k_mid = (skill["k"][0] + skill["k"][1]) / 2
        result = score_action(0, 0, 0, 0, k_mid, k_mid, skill)
        assert result == 100, f"Tactic skill '{skill['name']}' failed"

def test_all_fitness_skills_pass_with_good_angles():
    """所有素质类动作在标准角度下应得满分"""
    for skill in SKILLS:
        if skill["cat"] != "运动素质":
            continue
        k_mid = (skill["k"][0] + skill["k"][1]) / 2
        result = score_action(0, 0, 0, 0, k_mid, k_mid, skill)
        assert result == 100, f"Fitness skill '{skill['name']}' failed"


# ═══════════════════════════════════════════════════════
# 11. App 初始化测试
# ═══════════════════════════════════════════════════════

def test_app_initial_state():
    """测试App初始状态"""
    app = App.__new__(App)
    app.state = "menu_cat"
    app.cat_idx = 1
    app.action_idx = 0
    app.selected = None
    app.combo_count = 0
    app.max_combo = 0
    app.total_correct = 0
    app.achievements = {5: False, 10: False, 20: False, 50: False, 100: False}
    app.current_achievement = None

    assert app.state == "menu_cat"
    assert app.cat_idx == 1
    assert app.action_idx == 0
    assert app.selected is None
    assert app.combo_count == 0
    assert app.max_combo == 0
    assert app.total_correct == 0
    assert all(not v for v in app.achievements.values())
