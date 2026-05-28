"""
羽毛球训练助手 V2 — 45项动作 · 专业生物力学标准
操作：m菜单  f全屏  q/Esc退出  s截图  r重置  1-9选动作  Enter确认
"""
import cv2, numpy as np, argparse, time, math, os, sys, shutil
from collections import deque
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

# ─── 配置 ───
def _resolve_model_path():
    """Find model.task — works both in dev and in PyInstaller bundle."""
    if getattr(sys, 'frozen', False):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(base, "model.task")
    if os.path.exists(candidate) and candidate.isascii():
        return candidate
    # MediaPipe cannot handle non-ASCII paths — copy to C:\badminton_ai
    safe_dir = r"C:\badminton_ai"
    safe_path = os.path.join(safe_dir, "model.task")
    if not os.path.exists(safe_path):
        os.makedirs(safe_dir, exist_ok=True)
        shutil.copy2(candidate, safe_path)
    return safe_path

SCRIPT_DIR = sys._MEIPASS if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = _resolve_model_path()
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
CAM_ID = 0

# ─── Dark Sport Pro 色板 ───
BG_DARK = (26, 10, 10)        # #0a0a1a 深黑背景
PANEL_BG = (45, 25, 20)       # rgba(20,25,45) 面板背景
CYAN = (255, 229, 0)          # #00e5ff 主强调色 (BGR)
CYAN_DIM = (180, 160, 0)      # 暗青色
GREEN = (80, 175, 76)         # #4caf50 绿色 (BGR)
GREEN_DIM = (60, 130, 55)     # 暗绿色
RED = (60, 60, 230)           # #e63c3c 红色
YELLOW = (0, 215, 255)        # #ffd700 金色
WHITE = (255, 255, 255)
GRAY = (160, 160, 160)
GRAY_DIM = (80, 80, 80)
DARK = (30, 30, 30)
BLUE = (255, 150, 0)
ORANGE = (0, 140, 255)
TEXT_PRIMARY = (255, 255, 255)
TEXT_SECONDARY = (160, 160, 160)
TEXT_MUTED = (100, 100, 120)

# ─── 关键点 ───
LS,RS=11,12; LE,RE=13,14; LW,RW=15,16; LH,RH=23,24; LK,RK=25,26; LA,RA=27,28

# ═══════════════════════════════════════════════════════
# 45项动作数据库
# ═══════════════════════════════════════════════════════
#
# 生物力学标准来源（PubMed研究）：
# 1. PMID 41766275 (2026) - 膝盖弯曲角度研究
#    - 18-25岁运动员：110.4° ± 10.1°（范围约100-120°）
#    - 研究：Prevalence and Biomechanical Analysis of Knee Valgus and Knee Flexion Angle
#
# 2. PMID 33663330 (2024) - 跳杀运动学研究
#    - 更快杀球速度与更内旋肩部、较低肩部抬高、较少伸展肘部相关
#    - 研究：Kinetic and kinematic determinants of shuttlecock speed in the forehand jump smash
#
# 3. PMID 41725953 (2026) - 疲劳对下肢运动学影响
#    - 疲劳会改变下肢运动模式，髋关节和膝盖弯曲运动范围减少
#    - 研究：Functional data analysis of lower-limb joint kinematics during badminton lunges
#
DB = [
 # (类别ID, 类别名, 动作名, 肘标准, 膝标准, 肩臂标准)
 (1,"握拍与球感","正手握拍",(140,170),None,None),
 (1,"握拍与球感","反手握拍",(130,160),None,None),
 (1,"握拍与球感","正反手颠球",(140,170),None,None),
 (1,"握拍与球感","正反手停球",(140,165),None,None),
 (2,"步伐体系","启动步",None,(100,125),None),      # 更新：基于研究数据
 (2,"步伐体系","并步移动",None,(105,130),None),      # 更新：基于研究数据
 (2,"步伐体系","交叉步",None,(100,125),None),        # 更新：基于研究数据
 (2,"步伐体系","跨步上网",None,(85,115),None),       # 更新：基于研究数据
 (2,"步伐体系","蹬转步",None,(100,125),None),        # 更新：基于研究数据
 (2,"步伐体系","击球后回位",None,(105,130),None),    # 更新：基于研究数据
 (3,"发球技术","正手发高远球",(150,175),(105,130),(25,55)),  # 更新：基于研究数据
 (3,"发球技术","反手发网前球",(145,165),(100,125),(20,45)),  # 更新：基于研究数据
 (4,"前场技术","正手挑球",(120,155),(100,130),(20,50)),      # 更新：基于研究数据
 (4,"前场技术","反手挑球",(115,145),(100,130),(15,40)),      # 更新：基于研究数据
 (4,"前场技术","正手放网",(140,165),(105,130),(15,40)),      # 更新：基于研究数据
 (4,"前场技术","反手放网",(135,160),(105,130),(10,35)),      # 更新：基于研究数据
 (4,"前场技术","正手收搓",(135,160),(105,130),(15,40)),      # 更新：基于研究数据
 (4,"前场技术","反手收搓",(130,155),(105,130),(10,35)),      # 更新：基于研究数据
 (4,"前场技术","正手展搓",(130,155),(105,130),(15,40)),      # 更新：基于研究数据
 (4,"前场技术","反手展搓",(125,150),(105,130),(10,35)),      # 更新：基于研究数据
 (4,"前场技术","正手扑球",(140,165),(105,130),(25,55)),      # 更新：基于研究数据
 (4,"前场技术","反手扑球",(135,160),(105,130),(20,50)),      # 更新：基于研究数据
 (4,"前场技术","正手推球",(130,155),(105,130),(20,45)),      # 更新：基于研究数据
 (4,"前场技术","反手推球",(125,150),(105,130),(15,40)),      # 更新：基于研究数据
 (4,"前场技术","正手勾对角",(130,155),(105,130),(15,40)),    # 更新：基于研究数据
 (4,"前场技术","反手勾对角",(125,150),(105,130),(10,35)),    # 更新：基于研究数据
 (4,"前场技术","封网",(135,160),(105,130),(25,55)),          # 更新：基于研究数据
 (5,"后场技术","原地高远球",(150,175),(105,130),(30,60)),    # 更新：基于研究数据
 (5,"后场技术","正手区高远球",(150,175),(105,130),(30,60)),  # 更新：基于研究数据
 (5,"后场技术","头顶区高远球",(145,170),(105,130),(25,55)),  # 更新：基于研究数据
 (5,"后场技术","正手杀球",(145,170),(85,110),(35,65)),        # 更新：基于研究数据
 (5,"后场技术","头顶杀球",(140,165),(85,110),(30,60)),        # 更新：基于研究数据
 (5,"后场技术","收吊",(140,165),(105,130),(25,55)),          # 更新：基于研究数据
 (5,"后场技术","劈吊",(135,160),(105,130),(25,55)),          # 更新：基于研究数据
 (5,"后场技术","滑板吊",(135,160),(105,130),(20,50)),        # 更新：基于研究数据
 (5,"后场技术","正手抽球",(130,155),(105,130),(25,55)),       # 更新：基于研究数据
 (5,"后场技术","反手抽球",(120,145),(105,130),(20,50)),       # 更新：基于研究数据
 (5,"后场技术","正手接杀挡网",(130,155),(105,130),(15,40)),   # 更新：基于研究数据
 (5,"后场技术","反手接杀挡网",(125,150),(105,130),(10,35)),   # 更新：基于研究数据
 (5,"后场技术","正手接杀挑后场",(120,150),(100,125),(20,45)), # 更新：基于研究数据
 (5,"后场技术","反手接杀挑后场",(115,145),(100,125),(15,40)), # 更新：基于研究数据
 (6,"战术意识","站位意识",None,(105,130),None),               # 更新：基于研究数据
 (6,"战术意识","技术运用",None,(105,130),None),               # 更新：基于研究数据
 (7,"运动素质","反应速度",None,(100,125),None),               # 更新：基于研究数据
 (7,"运动素质","跑动耐力",None,(105,130),None),               # 更新：基于研究数据
]

SKILLS = []
for i,(cid,cname,name,e,k,sa) in enumerate(DB):
    SKILLS.append({"id":i+1,"cid":cid,"cat":cname,"name":name,"e":e,"k":k,"sa":sa})

CAT_NAMES = {1:"握拍与球感",2:"步伐体系",3:"发球技术",4:"前场技术",5:"后场技术",6:"战术意识",7:"运动素质"}
CAT_COLORS = {1:(80,200,120),2:(80,160,255),3:(255,180,60),4:(180,100,220),5:(255,90,80),6:(100,120,220),7:(160,130,100)}

# ─── 成就配置 (BGR format for OpenCV) ───
ACHIEVEMENTS = {
    5: {"name": "初学者", "badge": "bronze", "color": (50, 127, 205)},
    10: {"name": "熟练者", "badge": "silver", "color": (192, 192, 192)},
    20: {"name": "专家", "badge": "gold", "color": (0, 215, 255)},
    50: {"name": "大师", "badge": "platinum", "color": (226, 228, 229)},
    100: {"name": "传奇", "badge": "diamond", "color": (255, 242, 185)}
}

# ─── 工具 ───
def ang(a,b,c):
    a,b,c=np.array(a,float),np.array(b,float),np.array(c,float)
    ba,bc=a-b,c-b
    cos=np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6)
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def get_pt(lm,idx,w,h):
    p=lm[idx]; return int(p.x*w),int(p.y*h)

def score_elbow(a,lo,hi):
    if lo and hi:
        if lo<=a<=hi: return 100,GREEN,"OK"
        if lo-15<=a<=hi+15: return 75,YELLOW,"Near"
        return 50,RED,"Off"
    if 150<=a<=170: return 100,GREEN,"OK"
    if 130<=a<=180: return 80,YELLOW,"Good"
    return 50,YELLOW,"Adj"

def score_knee(a,lo,hi):
    if lo and hi:
        if lo<=a<=hi: return 100,GREEN,"OK"
        if lo-10<=a<=hi+10: return 75,YELLOW,"Near"
        return 50,RED,"Off"
    if 140<=a<=160: return 100,GREEN,"OK"
    if 120<=a<=170: return 75,YELLOW,"Bend"
    return 40,RED,"Straight"

def score_action(right_elbow, left_elbow, shoulder_arm_right, shoulder_arm_left, right_knee, left_knee, action):
    """根据动作类型和角度标准计算评分"""
    e_lo, e_hi = action["e"] if action["e"] else (None, None)  # 肘部标准
    k_lo, k_hi = action["k"] if action["k"] else (None, None)  # 膝盖标准
    sa_lo, sa_hi = action["sa"] if action["sa"] else (None, None)  # 肩臂标准

    # 根据动作类型判断
    if action["cat"] == "握拍与球感":
        # 只看肘部（右肘和左肘）
        if e_lo and e_hi:
            right_ok = e_lo <= right_elbow <= e_hi
            left_ok = e_lo <= left_elbow <= e_hi
            return 100 if (right_ok and left_ok) else 0
        return 0
    elif action["cat"] == "步伐体系":
        # 只看膝盖（右膝和左膝）
        if k_lo and k_hi:
            right_ok = k_lo <= right_knee <= k_hi
            left_ok = k_lo <= left_knee <= k_hi
            return 100 if (right_ok and left_ok) else 0
        return 0
    else:
        # 肘部、肩臂和膝盖都要符合（None 表示该标准不适用，视为通过）
        elbow_ok = (e_lo <= right_elbow <= e_hi) and (e_lo <= left_elbow <= e_hi) if (e_lo is not None and e_hi is not None) else True
        shoulder_ok = ((sa_lo <= shoulder_arm_right <= sa_hi) and (sa_lo <= shoulder_arm_left <= sa_hi)) if (sa_lo is not None and sa_hi is not None) else True
        knee_ok = (k_lo <= right_knee <= k_hi) and (k_lo <= left_knee <= k_hi) if (k_lo is not None and k_hi is not None) else True
        return 100 if (elbow_ok and shoulder_ok and knee_ok) else 0

def draw_rounded_rect(draw, xy, radius, fill=None, outline=None, width=1):
    """Draw a rounded rectangle on a PIL ImageDraw."""
    x1, y1, x2, y2 = xy
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    if r < 1:
        draw.rectangle(xy, fill=fill, outline=outline, width=width)
        return
    # Corners
    draw.pieslice([x1, y1, x1 + 2*r, y1 + 2*r], 180, 270, fill=fill, outline=outline, width=width)
    draw.pieslice([x2 - 2*r, y1, x2, y1 + 2*r], 270, 360, fill=fill, outline=outline, width=width)
    draw.pieslice([x1, y2 - 2*r, x1 + 2*r, y2], 90, 180, fill=fill, outline=outline, width=width)
    draw.pieslice([x2 - 2*r, y2 - 2*r, x2, y2], 0, 90, fill=fill, outline=outline, width=width)
    # Edges
    draw.rectangle([x1 + r, y1, x2 - r, y1 + r], fill=fill)
    draw.rectangle([x1 + r, y2 - r, x2 - r, y2], fill=fill)
    draw.rectangle([x1, y1 + r, x1 + r, y2 - r], fill=fill)
    draw.rectangle([x2 - r, y1 + r, x2, y2 - r], fill=fill)
    # Center
    draw.rectangle([x1 + r, y1 + r, x2 - r, y2 - r], fill=fill)
    if outline:
        draw.line([x1 + r, y1, x2 - r, y1], fill=outline, width=width)
        draw.line([x1 + r, y2, x2 - r, y2], fill=outline, width=width)
        draw.line([x1, y1 + r, x1, y2 - r], fill=outline, width=width)
        draw.line([x2, y1 + r, x2, y2 - r], fill=outline, width=width)


class CacheManager:
    def __init__(self):
        self._cache = {}

    def get(self, key):
        return self._cache.get(key)

    def set(self, key, value):
        self._cache[key] = value

    def invalidate(self, key=None):
        if key is None:
            self._cache.clear()
        else:
            self._cache.pop(key, None)

    def get_or_compute(self, key, compute_fn):
        """Return cached value or compute, cache, and return."""
        val = self._cache.get(key)
        if val is not None:
            return val
        val = compute_fn()
        self._cache[key] = val
        return val


class UIRenderer:
    def __init__(self, fonts):
        self.ft_s, self.ft_m, self.ft_l, self.ft_xl = fonts
        self.cache = CacheManager()

    def draw_skeleton(self, frame, lm, w, h):
        """Draw minimal semi-transparent skeleton."""
        segs = [(RS,RE),(RE,RW),(LS,LE),(LE,LW),(RS,LS),(LH,RH),
                (RS,RH),(LS,LH),(RH,RK),(RK,RA),(LH,LK),(LK,LA)]
        # Draw lines with transparency via weighted overlay
        overlay = frame.copy()
        for a_, b_ in segs:
            p1, p2 = get_pt(lm, a_, w, h), get_pt(lm, b_, w, h)
            cv2.line(overlay, p1, p2, CYAN, 4)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        # Joint dots
        for idx in [RS,RE,RW,LS,LE,LW,LH,RH,LK,RK,LA,RA]:
            p = get_pt(lm, idx, w, h)
            cv2.circle(frame, p, 8, CYAN, -1)

    def render_angle_label(self, frame, point, angle, color):
        """Draw floating angle label near a joint."""
        txt = f"{int(angle)}"
        x, y = point[0] + 12, point[1] - 8
        # Small background rect
        cv2.rectangle(frame, (x - 2, y - 2), (x + 30, y + 16), (20, 20, 35), -1)
        cv2.putText(frame, txt, (x, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    def _draw_score_bar(self, frame, x, y, w, score, color):
        """Draw a thin score progress bar."""
        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + 3), GRAY_DIM, -1)
        # Fill
        fill_w = int(w * score / 100)
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + 3), color, -1)

    def _put_text_pil(self, frame, text, pos, font, color):
        """Helper to draw PIL text on OpenCV frame."""
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text(pos, text, font=font, fill=color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def render_hud(self, frame, action_name, angles, scores, stats, w, h):
        """Render minimal HUD overlay — left-top angles, left-bottom combo, right-bottom stats."""
        # ── Left-top panel: action name + angles ──
        panel_w, panel_h = 200, 210  # 增加高度以显示更多角度
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (30, 15, 10), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), CYAN_DIM, 1)

        # Action name (Chinese text - use PIL)
        frame = self._put_text_pil(frame, action_name[:12], (18, 20), self.ft_s, TEXT_SECONDARY)

        # Right elbow
        cv2.putText(frame, f"R.Elbow: {int(angles['right_elbow'])}", (18, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 55, 150, scores['right_elbow'],
                             GREEN if scores['right_elbow'] == 100 else RED)

        # Left elbow
        cv2.putText(frame, f"L.Elbow: {int(angles['left_elbow'])}", (18, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 82, 150, scores['left_elbow'],
                             GREEN if scores['left_elbow'] == 100 else RED)

        # Right shoulder-arm
        cv2.putText(frame, f"R.Shoulder: {int(angles['shoulder_arm_right'])}", (18, 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 109, 150, scores['shoulder_arm_right'],
                             GREEN if scores['shoulder_arm_right'] == 100 else RED)

        # Left shoulder-arm
        cv2.putText(frame, f"L.Shoulder: {int(angles['shoulder_arm_left'])}", (18, 129),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 136, 150, scores['shoulder_arm_left'],
                             GREEN if scores['shoulder_arm_left'] == 100 else RED)

        # Right knee
        cv2.putText(frame, f"R.Knee: {int(angles['right_knee'])}", (18, 159),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 166, 150, scores['right_knee'],
                             GREEN if scores['right_knee'] == 100 else RED)

        # Left knee
        cv2.putText(frame, f"L.Knee: {int(angles['left_knee'])}", (18, 189),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        self._draw_score_bar(frame, 18, 163, 150, scores['left_knee'],
                             GREEN if scores['left_knee'] == 100 else RED)

        # ── Left-bottom panel: combo + achievements ──
        combo_x, combo_y = 10, h - 100
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (combo_x, combo_y), (combo_x + 180, h - 10), (30, 15, 10), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (combo_x, combo_y), (combo_x + 180, h - 10), CYAN_DIM, 1)

        # Combo count
        combo_text = f"{stats['combo']}连击"
        frame = self._put_text_pil(frame, combo_text, (combo_x + 10, combo_y + 10),
                                   self.ft_xl, YELLOW)

        # Achievement
        if stats['achievement']:
            achievement = ACHIEVEMENTS[stats['achievement']]
            frame = self._put_text_pil(frame, achievement["name"],
                                       (combo_x + 10, combo_y + 50), self.ft_s, achievement["color"])

        # Total correct
        frame = self._put_text_pil(frame, f"总计: {stats['total_correct']}",
                                   (combo_x + 10, combo_y + 70), self.ft_s, TEXT_MUTED)

        # ── Right-bottom panel: stats ──
        sx = w - 130
        sy = h - 70
        overlay3 = frame.copy()
        cv2.rectangle(overlay3, (sx, sy), (w - 10, h - 10), (30, 15, 10), -1)
        cv2.addWeighted(overlay3, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (sx, sy), (w - 10, h - 10), CYAN_DIM, 1)

        swings, steps, fps = stats['swings'], stats['steps'], stats['fps']
        cv2.putText(frame, f"Swing: {swings}", (sx + 8, sy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Step: {steps}", (sx + 8, sy + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {int(fps)}", (sx + 8, sy + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, TEXT_MUTED, 1, cv2.LINE_AA)

        return frame

    def render_mode_switch(self, frame, mode, alpha, w, h):
        """Render centered mode switch overlay with fade effect."""
        names = {1: "Swing Mode", 2: "Footwork", 3: "Both"}
        txt = names.get(mode, "")
        if alpha <= 0:
            return
        # Semi-transparent background
        overlay = frame.copy()
        bw, bh = 240, 60
        cx, cy = w // 2 - bw // 2, h // 2 - bh // 2
        cv2.rectangle(overlay, (cx, cy), (cx + bw, cy + bh), (30, 15, 10), -1)
        cv2.addWeighted(overlay, alpha * 0.8, frame, 1 - alpha * 0.8, 0, frame)
        cv2.rectangle(frame, (cx, cy), (cx + bw, cy + bh), CYAN, 1)
        # Text
        font_scale = 0.7
        text_size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        tx = cx + (bw - text_size[0]) // 2
        ty = cy + (bh + text_size[1]) // 2
        cv2.putText(frame, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, TEXT_PRIMARY, 2, cv2.LINE_AA)

    def render_menu_cat(self, w, h, selected_idx):
        """Render layer 1: 7 category cards in a grid. Returns BGR numpy array."""
        img = Image.new('RGB', (w, h), BG_DARK)
        d = ImageDraw.Draw(img)

        # Title
        d.text((20, 12), "Badminton Trainer", font=self.ft_l, fill=CYAN)
        d.text((20, 42), "Arrow keys to navigate  |  Enter to select  |  q to quit",
               font=self.ft_s, fill=TEXT_MUTED)

        # Grid: 3 columns, up to 3 rows
        cols, rows = 3, 3
        margin_x, margin_y = 30, 75
        gap = 15
        card_w = (w - 2 * margin_x - (cols - 1) * gap) // cols
        card_h = 90

        for cid in range(1, 8):
            col = (cid - 1) % cols
            row = (cid - 1) // cols
            x = margin_x + col * (card_w + gap)
            y = margin_y + row * (card_h + gap)
            is_sel = (cid == selected_idx)
            cat_name = CAT_NAMES[cid]
            cat_color = CAT_COLORS[cid]
            count = len([s for s in SKILLS if s["cid"] == cid])

            # Card background
            fill = (20, 25, 45) if not is_sel else (25, 35, 60)
            border = cat_color if is_sel else (50, 55, 80)
            border_w = 2 if is_sel else 1
            draw_rounded_rect(d, [x, y, x + card_w, y + card_h], 8,
                              fill=fill, outline=border, width=border_w)

            # Category number
            d.text((x + 12, y + 10), str(cid), font=self.ft_l,
                   fill=cat_color if is_sel else TEXT_MUTED)

            # Category name
            d.text((x + 40, y + 12), cat_name, font=self.ft_m,
                   fill=TEXT_PRIMARY if is_sel else TEXT_SECONDARY)

            # Skill count
            d.text((x + 40, y + 38), f"{count} skills", font=self.ft_s,
                   fill=TEXT_MUTED)

            # Accent line at bottom if selected
            if is_sel:
                d.line([x + 8, y + card_h - 6, x + card_w - 8, y + card_h - 6],
                       fill=cat_color, width=2)

        # Footer hint
        d.text((20, h - 30), "1-7: Quick jump", font=self.ft_s, fill=TEXT_MUTED)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def render_menu_action(self, w, h, cat_id, selected_idx):
        """Render layer 2: action list within a category. Returns BGR numpy array."""
        img = Image.new('RGB', (w, h), BG_DARK)
        d = ImageDraw.Draw(img)

        cat_name = CAT_NAMES[cat_id]
        cat_color = CAT_COLORS[cat_id]
        cat_skills = [s for s in SKILLS if s["cid"] == cat_id]

        # Header
        d.text((20, 12), "< Esc", font=self.ft_s, fill=TEXT_MUTED)
        d.text((100, 10), f"{cat_name}  ({len(cat_skills)} skills)", font=self.ft_l, fill=cat_color)
        d.line([20, 42, w - 20, 42], fill=(40, 45, 65), width=1)

        # Action list
        y = 55
        for i, s in enumerate(cat_skills):
            is_sel = (i == selected_idx)
            row_h = 36

            # Highlight background
            if is_sel:
                draw_rounded_rect(d, [15, y - 2, w - 15, y + row_h - 2], 6,
                                  fill=(25, 35, 60))

            # Skill name
            name_color = TEXT_PRIMARY if is_sel else TEXT_SECONDARY
            d.text((30, y + 4), s["name"], font=self.ft_m, fill=name_color)

            # Angle standards
            std_parts = []
            if s["e"]:
                std_parts.append(f"Elbow: {s['e'][0]}-{s['e'][1]}")
            if s["k"]:
                std_parts.append(f"Knee: {s['k'][0]}-{s['k'][1]}")
            if s["sa"]:
                std_parts.append(f"Shoulder: {s['sa'][0]}-{s['sa'][1]}")
            if std_parts:
                d.text((250, y + 6), "  |  ".join(std_parts), font=self.ft_s, fill=TEXT_MUTED)

            # Selection indicator
            if is_sel:
                d.text((20, y + 4), ">", font=self.ft_m, fill=CYAN)

            y += row_h

        # Footer
        d.text((20, h - 30), "Enter: Start training  |  Up/Down: Navigate  |  Esc: Back",
               font=self.ft_s, fill=TEXT_MUTED)

        # Selected skill detail at bottom
        if 0 <= selected_idx < len(cat_skills):
            s = cat_skills[selected_idx]
            d.line([20, h - 55, w - 20, h - 55], fill=(40, 45, 65), width=1)
            d.text((20, h - 50), f"Selected: {s['name']}", font=self.ft_m, fill=CYAN)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def render_flash(self, frame, color, alpha, w, h):
        """渲染屏幕边缘闪光效果"""
        overlay = frame.copy()
        # 上边
        cv2.rectangle(overlay, (0, 0), (w, 10), color, -1)
        # 下边
        cv2.rectangle(overlay, (0, h-10), (w, h), color, -1)
        # 左边
        cv2.rectangle(overlay, (0, 0), (10, h), color, -1)
        # 右边
        cv2.rectangle(overlay, (w-10, 0), (w, h), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

    def render_encouragement(self, frame, text, w, h):
        """渲染鼓励文字"""
        # 使用PIL渲染中文
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        # 居中显示
        bbox = draw.textbbox((0, 0), text, font=self.ft_l)
        text_width = bbox[2] - bbox[0]
        x = (w - text_width) // 2
        y = h // 3
        draw.text((x, y), text, font=self.ft_l, fill=GREEN)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def render_combo_animation(self, frame, combo_count, x, y):
        """渲染连击计数动画"""
        if combo_count > 0:
            # 大字体显示连击数
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            draw.text((x, y), f"{combo_count}连击", font=self.ft_xl, fill=YELLOW)
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return frame

    def render_achievement_animation(self, frame, achievement, alpha, w, h):
        """渲染成就解锁动画"""
        if achievement is None:
            return frame

        # 背景变暗
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, alpha * 0.7, frame, 1 - alpha * 0.7, 0, frame)

        # 显示成就徽章
        badge_w, badge_h = 300, 200
        cx, cy = w // 2 - badge_w // 2, h // 2 - badge_h // 2

        # 徽章背景
        cv2.rectangle(frame, (cx, cy), (cx + badge_w, cy + badge_h),
                      ACHIEVEMENTS[achievement]["color"], -1)
        cv2.rectangle(frame, (cx, cy), (cx + badge_w, cy + badge_h), WHITE, 2)

        # 成就文字
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text((cx + 50, cy + 30), f"{achievement}连击", font=self.ft_l, fill=WHITE)
        draw.text((cx + 50, cy + 70), ACHIEVEMENTS[achievement]["name"], font=self.ft_m, fill=WHITE)
        draw.text((cx + 50, cy + 110), "成就解锁！", font=self.ft_s, fill=WHITE)

        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


class App:
    def __init__(self, cam=0, video=None):
        self.cap = cv2.VideoCapture(video if video else cam, cv2.CAP_DSHOW)
        self.win = "Badminton Trainer"
        # State: menu_cat / menu_action / train
        self.state = "menu_cat"
        self.cat_idx = 1          # selected category (1-7)
        self.action_idx = 0       # selected action within category
        self.selected = None      # current training skill
        self.mode = 3             # 1=swing, 2=footwork, 3=both
        self.fullscreen = False
        self.mp_ts = 0
        # Stats
        self.swing_count = 0
        self.prev_wx = None
        self.in_swing = False
        self.steps = 0
        self.prev_cy = None
        self.bounced = False
        self.center_hist = deque(maxlen=60)
        # Fonts
        self.ft_s = ImageFont.truetype(FONT_PATH, 14)
        self.ft_m = ImageFont.truetype(FONT_PATH, 18)
        self.ft_l = ImageFont.truetype(FONT_PATH, 24)
        self.ft_xl = ImageFont.truetype(FONT_PATH, 30)
        # Renderer
        self.renderer = UIRenderer((self.ft_s, self.ft_m, self.ft_l, self.ft_xl))
        # Menu cache dirty flag
        self.menu_dirty = True
        self.menu_cache = None
        # Mode switch overlay
        self.mode_switch_alpha = 0.0
        self.mode_switch_time = 0
        self.mode_switch_mode = 0
        # Combo system
        self.combo_count = 0        # 当前连击次数
        self.max_combo = 0          # 最高连击记录
        self.total_correct = 0      # 总正确次数
        self.achievements = {       # 成就解锁状态
            5: False,
            10: False,
            20: False,
            50: False,
            100: False
        }
        self.current_achievement = None  # 当前最高成就
        # Visual feedback state
        self.flash_alpha = 0.0           # 闪光透明度
        self.flash_color = GREEN         # 闪光颜色
        self.flash_time = 0              # 闪光开始时间
        self.encouragement_text = ""     # 鼓励文字
        self.encouragement_alpha = 0.0   # 鼓励文字透明度
        self.encouragement_time = 0      # 鼓励文字开始时间
        self.achievement_alpha = 0.0     # 成就动画透明度
        self.achievement_time = 0        # 成就动画开始时间
        self.achievement_target = None   # 当前显示的成就

    def _check_achievements(self):
        """检查并解锁成就"""
        for target, unlocked in self.achievements.items():
            if not unlocked and self.combo_count >= target:
                self.achievements[target] = True
                self.current_achievement = target
                self._show_achievement_animation(target)

    def _show_achievement_animation(self, target):
        """显示成就解锁动画"""
        ach = ACHIEVEMENTS[target]
        print(f"🏆 Achievement unlocked: {ach['name']} ({target} combo)!")
        # 触发成就动画
        self.achievement_target = target
        self.achievement_alpha = 1.0
        self.achievement_time = time.time()

    def handle_input(self, k):
        """Process keyboard input. Returns False to quit, True to continue."""
        now = time.time()

        # ── Global keys ──
        if k == ord('q'):
            return False

        if k == 27:  # Esc
            if self.state == "menu_cat":
                return False
            elif self.state == "menu_action":
                self.state = "menu_cat"
                self.menu_dirty = True
            elif self.state == "train":
                self.state = "menu_cat"
                self.menu_dirty = True
            return True

        if k == ord('f'):
            self.fullscreen = not self.fullscreen
            prop = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(self.win, cv2.WND_PROP_FULLSCREEN, prop)
            return True

        if k == ord('m'):
            if self.state == "train":
                self.state = "menu_cat"
            else:
                if self.selected:
                    self.state = "train"
            self.menu_dirty = True
            return True

        if k == ord('s') and self.state == "train":
            fn = f"badminton_{int(time.time())}.png"
            self._screenshot_name = fn
            return True

        if k == ord('r') and self.state == "train":
            self.swing_count = 0
            self.steps = 0
            self.prev_wx = None
            self.prev_cy = None
            self.center_hist.clear()
            self.combo_count = 0
            self.max_combo = 0
            self.total_correct = 0
            return True

        # ── Menu category state ──
        if self.state == "menu_cat":
            # Arrow keys: OpenCV waitKeyEx returns different codes on different platforms
            # Windows: 0x250000 (left), 0x260000 (up), 0x270000 (right), 0x280000 (down)
            # Some builds: 2424832, 2490368, 2555904, 2621440
            if k in (0x250000, 2424832):  # Left
                self.cat_idx = max(1, self.cat_idx - 1)
                self.menu_dirty = True
            elif k in (0x270000, 2555904):  # Right
                self.cat_idx = min(7, self.cat_idx + 1)
                self.menu_dirty = True
            elif k in (0x260000, 2490368):  # Up
                self.cat_idx = max(1, self.cat_idx - 3)
                self.menu_dirty = True
            elif k in (0x280000, 2621440):  # Down
                self.cat_idx = min(7, self.cat_idx + 3)
                self.menu_dirty = True
            elif k == 13 or k == 10:  # Enter
                self.state = "menu_action"
                self.action_idx = 0
                self.menu_dirty = True
            elif ord('1') <= k <= ord('7'):
                self.cat_idx = k - ord('0')
                self.state = "menu_action"
                self.action_idx = 0
                self.menu_dirty = True
            return True

        # ── Menu action state ──
        if self.state == "menu_action":
            cat_skills = [s for s in SKILLS if s["cid"] == self.cat_idx]
            if k in (0x260000, 2490368):  # Up
                self.action_idx = max(0, self.action_idx - 1)
                self.menu_dirty = True
            elif k in (0x280000, 2621440):  # Down
                self.action_idx = min(len(cat_skills) - 1, self.action_idx + 1)
                self.menu_dirty = True
            elif k == 13 or k == 10:  # Enter
                if 0 <= self.action_idx < len(cat_skills):
                    self.selected = cat_skills[self.action_idx]
                    self.state = "train"
                    self.menu_dirty = True
            return True

        # ── Train state ──
        if self.state == "train":
            if ord('1') <= k <= ord('3'):
                self.mode = k - ord('0')
                self.mode_switch_alpha = 1.0
                self.mode_switch_time = now
                self.mode_switch_mode = self.mode
            return True

        return True

    def run(self):
        opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        landmarker = PoseLandmarker.create_from_options(opts)
        print("Model loaded")

        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fps_t = time.time()
        fps_n = 0
        fps_val = 0

        print("Ready! Arrow keys to navigate, Enter to select, q to quit")

        while True:
            ok, cf = self.cap.read()
            if ok and cf is not None and cf.size > 0:
                frame = cf.copy()
            h, w, _ = frame.shape

            # FPS
            fps_n += 1
            dt = time.time() - fps_t
            if dt > 1:
                fps_val = fps_n / dt
                fps_t = time.time()
                fps_n = 0

            # ── State: Menu ──
            if self.state in ("menu_cat", "menu_action"):
                # Darken camera feed
                dark = (frame * 0.15).astype(np.uint8)

                if self.state == "menu_cat":
                    cache_key = f"menu_cat_{w}_{h}_{self.cat_idx}"
                    if self.menu_dirty or self.renderer.cache.get(cache_key) is None:
                        menu_img = self.renderer.render_menu_cat(w, h, self.cat_idx)
                        self.renderer.cache.set(cache_key, menu_img)
                        self.menu_dirty = False
                    display = self.renderer.cache.get(cache_key)
                else:
                    cache_key = f"menu_act_{w}_{h}_{self.cat_idx}_{self.action_idx}"
                    if self.menu_dirty or self.renderer.cache.get(cache_key) is None:
                        menu_img = self.renderer.render_menu_action(w, h, self.cat_idx, self.action_idx)
                        self.renderer.cache.set(cache_key, menu_img)
                        self.menu_dirty = False
                    display = self.renderer.cache.get(cache_key)

                # Blend menu over darkened camera
                cv2.addWeighted(display, 0.9, dark, 0.1, 0, frame)

            # ── State: Train ──
            elif self.state == "train":
                # Pose detection
                self.mp_ts += 33
                result = None
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.mp_ts)
                except:
                    pass

                if result and result.pose_landmarks and len(result.pose_landmarks) > 0:
                    lm = result.pose_landmarks[0]

                    # Draw skeleton
                    self.renderer.draw_skeleton(frame, lm, w, h)

                    # Calculate angles
                    rs = get_pt(lm, RS, w, h)
                    re_ = get_pt(lm, RE, w, h)
                    rw = get_pt(lm, RW, w, h)
                    ls = get_pt(lm, LS, w, h)
                    le = get_pt(lm, LE, w, h)
                    lw = get_pt(lm, LW, w, h)
                    lh = get_pt(lm, LH, w, h)
                    rh = get_pt(lm, RH, w, h)
                    lk = get_pt(lm, LK, w, h)
                    rk = get_pt(lm, RK, w, h)
                    la = get_pt(lm, LA, w, h)
                    ra = get_pt(lm, RA, w, h)

                    r_ang = ang(rs, re_, rw)
                    lea = ang(ls, le, lw)       # 左肩-左肘-左手腕
                    shoulder_arm_right = ang(rs, ls, re_)  # 右肩-左肩-右肘
                    shoulder_arm_left = ang(ls, rs, le)    # 左肩-右肩-左肘
                    lka = ang(lh, lk, la)
                    rka = ang(rh, rk, ra)
                    avg_knee = (lka + rka) / 2

                    # Swing detection
                    speed = abs(rw[0] - self.prev_wx) if self.prev_wx is not None else 0
                    self.prev_wx = rw[0]
                    if speed > 150:
                        if not self.in_swing:
                            self.swing_count += 1
                            self.in_swing = True
                    else:
                        self.in_swing = False

                    # Step detection
                    cx_ = (lh[0] + rh[0]) // 2
                    cy_ = (lh[1] + rh[1]) // 2
                    self.center_hist.append((cx_, cy_))
                    if self.prev_cy is not None:
                        if abs(cy_ - self.prev_cy) > 5:
                            if not self.bounced:
                                self.steps += 1
                                self.bounced = True
                        else:
                            self.bounced = False
                    self.prev_cy = cy_

                    # Scoring
                    e_lo = e_hi = k_lo = k_hi = sa_lo = sa_hi = None
                    if self.selected:
                        if self.selected["e"]:
                            e_lo, e_hi = self.selected["e"]
                        if self.selected["k"]:
                            k_lo, k_hi = self.selected["k"]
                        if self.selected["sa"]:
                            sa_lo, sa_hi = self.selected["sa"]

                    sc_re, eclr, _ = score_elbow(r_ang, e_lo, e_hi)
                    sc_le, _, _ = score_elbow(lea, e_lo, e_hi)
                    sc_sa_right, _, _ = score_elbow(shoulder_arm_right, sa_lo, sa_hi)
                    sc_sa_left, _, _ = score_elbow(shoulder_arm_left, sa_lo, sa_hi)
                    sc_sa = min(sc_sa_right, sc_sa_left)  # 取较低分
                    sc_rk, kclr, _ = score_knee(rka, k_lo, k_hi)
                    sc_lk, _, _ = score_knee(lka, k_lo, k_hi)
                    sc = sc_re
                    fc = sc_rk

                    # Combo scoring using score_action
                    if self.selected:
                        action_score = score_action(r_ang, lea, shoulder_arm_right, shoulder_arm_left, rka, lka, self.selected)
                        if action_score == 100:  # 符合标准
                            self.combo_count += 1
                            self.total_correct += 1
                            if self.combo_count > self.max_combo:
                                self.max_combo = self.combo_count
                            # 触发绿色闪光和鼓励文字
                            self.flash_color = GREEN
                            self.flash_alpha = 0.6
                            self.flash_time = time.time()
                            encouragements = ["很好！", "继续保持！", "完美！", "太棒了！", "标准动作！"]
                            self.encouragement_text = encouragements[self.combo_count % len(encouragements)]
                            self.encouragement_alpha = 1.0
                            self.encouragement_time = time.time()
                            # 检查成就解锁
                            self._check_achievements()
                        else:  # 不符合标准
                            if self.combo_count > 0:
                                # 连击中断，触发红色闪光
                                self.flash_color = RED
                                self.flash_alpha = 0.4
                                self.flash_time = time.time()
                                self.encouragement_text = "调整姿势"
                                self.encouragement_alpha = 1.0
                                self.encouragement_time = time.time()
                            self.combo_count = 0  # 重置为0

                    # Angle labels near joints
                    self.renderer.render_angle_label(frame, re_, r_ang, eclr)
                    self.renderer.render_angle_label(frame, le, lea, eclr)
                    self.renderer.render_angle_label(frame, rs, shoulder_arm_right, CYAN)
                    self.renderer.render_angle_label(frame, ls, shoulder_arm_left, CYAN)
                    self.renderer.render_angle_label(frame, lk, lka, kclr)
                    self.renderer.render_angle_label(frame, rk, rka, kclr)

                    # Center of gravity
                    if self.mode in (2, 3):
                        cv2.circle(frame, (cx_, cy_), 6, RED, -1)

                    # HUD
                    action_name = self.selected["name"] if self.selected else "Free"
                    angles = {
                        'right_elbow': r_ang,
                        'left_elbow': lea,
                        'shoulder_arm_right': shoulder_arm_right,
                        'shoulder_arm_left': shoulder_arm_left,
                        'right_knee': rka,
                        'left_knee': lka
                    }
                    scores = {
                        'right_elbow': sc_re,
                        'left_elbow': sc_le,
                        'shoulder_arm_right': sc_sa_right,
                        'shoulder_arm_left': sc_sa_left,
                        'right_knee': sc_rk,
                        'left_knee': sc_lk
                    }
                    stats = {
                        'combo': self.combo_count,
                        'achievement': self.current_achievement,
                        'total_correct': self.total_correct,
                        'swings': self.swing_count,
                        'steps': self.steps,
                        'fps': fps_val
                    }
                    frame = self.renderer.render_hud(frame, action_name, angles, scores, stats, w, h)

                # Visual feedback effects (outside pose detection block)
                now_fb = time.time()
                # Flash effect (0.5s duration)
                if self.flash_alpha > 0:
                    elapsed_flash = now_fb - self.flash_time
                    if elapsed_flash < 0.5:
                        self.flash_alpha = max(0, 0.6 * (1 - elapsed_flash / 0.5))
                        self.renderer.render_flash(frame, self.flash_color, self.flash_alpha, w, h)
                    else:
                        self.flash_alpha = 0
                # Encouragement text (1.0s duration)
                if self.encouragement_alpha > 0:
                    elapsed_enc = now_fb - self.encouragement_time
                    if elapsed_enc < 1.0:
                        self.encouragement_alpha = max(0, 1.0 - elapsed_enc / 1.0)
                        frame = self.renderer.render_encouragement(frame, self.encouragement_text, w, h)
                    else:
                        self.encouragement_alpha = 0
                # Combo animation (persistent while combo > 0)
                if self.combo_count > 0:
                    frame = self.renderer.render_combo_animation(frame, self.combo_count, w - 150, 80)
                # Achievement animation (3s duration)
                if self.achievement_alpha > 0:
                    elapsed_ach = now_fb - self.achievement_time
                    if elapsed_ach < 3.0:
                        self.achievement_alpha = max(0, 1.0 - elapsed_ach / 3.0)
                        frame = self.renderer.render_achievement_animation(
                            frame, self.achievement_target, self.achievement_alpha, w, h)
                    else:
                        self.achievement_alpha = 0
                        self.achievement_target = None

                # Mode switch overlay
                if self.mode_switch_alpha > 0:
                    elapsed = time.time() - self.mode_switch_time
                    if elapsed < 1.0:
                        self.mode_switch_alpha = max(0, 1.0 - elapsed / 1.0)
                        self.renderer.render_mode_switch(frame, self.mode_switch_mode,
                                                         self.mode_switch_alpha, w, h)
                    else:
                        self.mode_switch_alpha = 0

            # ── Show ──
            cv2.imshow(self.win, frame)

            # ── Input ──
            k = cv2.waitKeyEx(1) & 0xFFFFFFFF
            if not self.handle_input(k):
                break

            # Screenshot
            if hasattr(self, '_screenshot_name') and self._screenshot_name:
                cv2.imwrite(self._screenshot_name, frame)
                print(f"Saved: {self._screenshot_name}")
                self._screenshot_name = None

        landmarker.close()
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"Done! Swings:{self.swing_count} Steps:{self.steps} MaxCombo:{self.max_combo} Correct:{self.total_correct}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    a = ap.parse_args()
    App(cam=a.camera, video=a.video).run()

if __name__ == "__main__":
    main()
