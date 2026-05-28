"""
羽毛球训练助手 V2 — 45项动作 · 专业生物力学标准
操作：m菜单  f全屏  q/Esc退出  s截图  r重置  1-9选动作  Enter确认
"""
import cv2, numpy as np, argparse, time, math, os
from collections import deque
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

# ─── 配置 ───
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.task") if SCRIPT_DIR.isascii() else r"C:\temp_mp\model.task"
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
DB = [
 # (类别ID, 类别名, 动作名, 肘标准, 膝标准)
 (1,"握拍与球感","正手握拍",None,None),
 (1,"握拍与球感","反手握拍",None,None),
 (1,"握拍与球感","正反手颠球",(140,170),None),
 (1,"握拍与球感","正反手停球",(140,165),None),
 (2,"步伐体系","启动步",None,(120,145)),
 (2,"步伐体系","并步移动",None,(130,155)),
 (2,"步伐体系","交叉步",None,(125,150)),
 (2,"步伐体系","跨步上网",None,(90,120)),
 (2,"步伐体系","蹬转步",None,(120,145)),
 (2,"步伐体系","击球后回位",None,(130,150)),
 (3,"发球技术","正手发高远球",(155,175),(145,165)),
 (3,"发球技术","反手发网前球",(145,165),(140,160)),
 (4,"前场技术","正手挑球",(120,155),(110,140)),
 (4,"前场技术","反手挑球",(115,145),(110,140)),
 (4,"前场技术","正手放网",(140,165),(130,155)),
 (4,"前场技术","反手放网",(135,160),(130,155)),
 (4,"前场技术","正手收搓",(135,160),(130,155)),
 (4,"前场技术","反手收搓",(130,155),(130,155)),
 (4,"前场技术","正手展搓",(130,155),(130,155)),
 (4,"前场技术","反手展搓",(125,150),(130,155)),
 (4,"前场技术","正手扑球",(140,165),(130,155)),
 (4,"前场技术","反手扑球",(135,160),(130,155)),
 (4,"前场技术","正手推球",(130,155),(130,155)),
 (4,"前场技术","反手推球",(125,150),(130,155)),
 (4,"前场技术","正手勾对角",(130,155),(130,155)),
 (4,"前场技术","反手勾对角",(125,150),(130,155)),
 (4,"前场技术","封网",(135,160),(130,155)),
 (5,"后场技术","原地高远球",(150,175),(145,165)),
 (5,"后场技术","正手区高远球",(150,175),(140,160)),
 (5,"后场技术","头顶区高远球",(145,170),(140,160)),
 (5,"后场技术","正手杀球",(145,170),(80,100)),
 (5,"后场技术","头顶杀球",(140,165),(80,100)),
 (5,"后场技术","收吊",(140,165),(145,165)),
 (5,"后场技术","劈吊",(135,160),(145,165)),
 (5,"后场技术","滑板吊",(135,160),(145,165)),
 (5,"后场技术","正手抽球",(130,155),(140,160)),
 (5,"后场技术","反手抽球",(120,145),(140,160)),
 (5,"后场技术","正手接杀挡网",(130,155),(130,155)),
 (5,"后场技术","反手接杀挡网",(125,150),(130,155)),
 (5,"后场技术","正手接杀挑后场",(120,150),(120,145)),
 (5,"后场技术","反手接杀挑后场",(115,145),(120,145)),
 (6,"战术意识","站位意识",None,(130,150)),
 (6,"战术意识","技术运用",None,None),
 (7,"运动素质","反应速度",None,(120,145)),
 (7,"运动素质","跑动耐力",None,(130,150)),
]

SKILLS = []
for i,(cid,cname,name,e,k) in enumerate(DB):
    SKILLS.append({"id":i+1,"cid":cid,"cat":cname,"name":name,"e":e,"k":k})

CAT_NAMES = {1:"握拍与球感",2:"步伐体系",3:"发球技术",4:"前场技术",5:"后场技术",6:"战术意识",7:"运动素质"}
CAT_COLORS = {1:(80,200,120),2:(80,160,255),3:(255,180,60),4:(180,100,220),5:(255,90,80),6:(100,120,220),7:(160,130,100)}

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
            cv2.line(overlay, p1, p2, CYAN, 2)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        # Joint dots
        for k_ in [RS,RE,RW,LS,LE,LW,LH,RH,LK,RK,LA,RA]:
            p = get_pt(lm, k_, w, h)
            cv2.circle(frame, p, 3, WHITE, -1)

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

    def render_hud(self, frame, action_name, elbow_angle, knee_angle,
                   elbow_score, knee_score, elbow_clr, knee_clr, stats, w, h):
        """Render minimal HUD overlay — top-left angles, bottom-right stats."""
        # ── Top-left panel: angles + scores ──
        panel_w, panel_h = 180, 100
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (30, 15, 10), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        # Border
        cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), CYAN_DIM, 1)

        # Action name
        cv2.putText(frame, action_name[:12], (18, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_SECONDARY, 1, cv2.LINE_AA)

        # Elbow
        cv2.putText(frame, f"Elbow", (18, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{int(elbow_angle)}", (65, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, elbow_clr, 2, cv2.LINE_AA)
        self._draw_score_bar(frame, 105, 44, 75, elbow_score, elbow_clr)
        cv2.putText(frame, f"{elbow_score}", (105, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, elbow_clr, 1, cv2.LINE_AA)

        # Knee
        cv2.putText(frame, f"Knee", (18, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{int(knee_angle)}", (65, 79),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, knee_clr, 2, cv2.LINE_AA)
        self._draw_score_bar(frame, 105, 71, 75, knee_score, knee_clr)
        cv2.putText(frame, f"{knee_score}", (105, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, knee_clr, 1, cv2.LINE_AA)

        # ── Bottom-right panel: stats ──
        sx = w - 130
        sy = h - 70
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (sx, sy), (w - 10, h - 10), (30, 15, 10), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (sx, sy), (w - 10, h - 10), CYAN_DIM, 1)

        swings, steps, fps = stats
        cv2.putText(frame, f"Swing: {swings}", (sx + 8, sy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Step: {steps}", (sx + 8, sy + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {int(fps)}", (sx + 8, sy + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, TEXT_MUTED, 1, cv2.LINE_AA)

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

    def render_cn(self, img, x, y, text, font=None, color=(255,255,255)):
        """在OpenCV图像上渲染中文"""
        if font is None: font = self.ft_m
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.text((x+1, y+1), text, font=font, fill=(0,0,0))
        d.text((x, y), text, font=font, fill=color)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def build_menu(self, w, h):
        """构建菜单图像（缓存）- 紧凑布局显示全部45个动作"""
        img = np.zeros((h, w, 3), dtype=np.uint8)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)

        # 标题
        d.text((20, 8), "羽毛球训练助手  45项动作", font=self.ft_l, fill=(255,140,30))
        buf_txt = f"  输入: {self.num_buf}_" if self.num_buf else ""
        d.text((20, 34), f"输入编号(1-45)选择 | Enter确认 | m关闭 | q退出{buf_txt}", font=self.ft_s, fill=(160,160,160))

        # 左侧：紧凑列表（两列布局）
        ft_tiny = ImageFont.truetype(FONT_PATH, 12)
        col_w = 250
        y = 58
        for cid in range(1, 8):
            cat_name = CAT_NAMES[cid]
            cat_color = CAT_COLORS[cid]
            cat_skills = [s for s in SKILLS if s["cid"] == cid]

            d.text((15, y), f"[{cid}] {cat_name}", font=self.ft_s, fill=cat_color)
            y += 18
            for si, s in enumerate(cat_skills):
                col = 0 if si < (len(cat_skills)+1)//2 else 1
                row = si if col == 0 else si - (len(cat_skills)+1)//2
                x = 20 + col * col_w
                yy = y + row * 16

                is_sel = self.selected and self.selected["id"] == s["id"]
                c = (255, 255, 100) if is_sel else (190, 190, 190)
                if is_sel:
                    d.rectangle([x-2, yy-1, x+col_w-10, yy+14], fill=(50, 50, 80))

                txt = f"{s['id']:2d}. {s['name']}"
                d.text((x, yy), txt, font=ft_tiny, fill=c)

                # 标准
                std_parts = []
                if s["e"]: std_parts.append(f"E:{s['e'][0]}-{s['e'][1]}")
                if s["k"]: std_parts.append(f"K:{s['k'][0]}-{s['k'][1]}")
                if std_parts:
                    d.text((x+150, yy), " ".join(std_parts), font=ft_tiny, fill=(100, 100, 120))

            rows = (len(cat_skills)+1)//2
            y += rows * 16 + 6

        # 右侧：选中动作详情
        rx = 520
        if self.selected:
            s = self.selected
            cat_color = CAT_COLORS.get(s["cid"], (255, 255, 255))
            d.rounded_rectangle([rx, 55, w-15, h-15], radius=10, fill=(30, 35, 55), outline=cat_color, width=2)
            d.text((rx+12, 62), f"{s['name']}", font=self.ft_xl, fill=cat_color)
            d.text((rx+12, 98), f"类别: {s['cat']}", font=self.ft_s, fill=(160, 160, 160))

            y2 = 125
            d.text((rx+12, y2), "专业角度标准", font=self.ft_l, fill=(80, 220, 240))
            y2 += 30
            if s["e"]:
                d.text((rx+12, y2), f"肘部: {s['e'][0]} - {s['e'][1]} 度", font=self.ft_m, fill=(80, 220, 100))
            else:
                d.text((rx+12, y2), "肘部: 无特定要求", font=self.ft_m, fill=(120, 120, 140))
            y2 += 28
            if s["k"]:
                d.text((rx+12, y2), f"膝盖: {s['k'][0]} - {s['k'][1]} 度", font=self.ft_m, fill=(80, 220, 100))
            else:
                d.text((rx+12, y2), "膝盖: 无特定要求", font=self.ft_m, fill=(120, 120, 140))

            y2 += 40
            d.text((rx+12, y2), "数据来源", font=self.ft_l, fill=(80, 220, 240))
            y2 += 28
            d.text((rx+12, y2), "BWF世界羽联教学体系", font=self.ft_s, fill=(120, 120, 140))
            y2 += 18
            d.text((rx+12, y2), "运动生物力学研究文献", font=self.ft_s, fill=(120, 120, 140))
            y2 += 18
            d.text((rx+12, y2), "中国羽毛球协会等级标准", font=self.ft_s, fill=(120, 120, 140))

            y2 = h - 45
            d.text((rx+12, y2), "Enter 开始训练", font=self.ft_l, fill=(255, 230, 80))
        else:
            d.rounded_rectangle([rx, 55, w-15, 200], radius=10, fill=(30, 35, 55), outline=(60, 70, 100), width=1)
            d.text((rx+12, 70), "输入编号 1-45", font=self.ft_l, fill=(160, 160, 160))
            d.text((rx+12, 105), "选择左侧动作", font=self.ft_m, fill=(120, 120, 140))
            d.text((rx+12, 135), "右侧显示详情", font=self.ft_m, fill=(120, 120, 140))

        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def draw_skeleton(self, img, lm, w, h):
        segs = [(RS,RE),(RE,RW),(LS,LE),(LE,LW),(RS,LS),(LH,RH),(RS,RH),(LS,LH),(RH,RK),(RK,RA),(LH,LK),(LK,LA)]
        for a_, b_ in segs:
            cv2.line(img, get_pt(lm,a_,w,h), get_pt(lm,b_,w,h), CYAN, 3)
        for k_ in [RS,RE,RW,LS,LE,LW,LH,RH,LK,RK,LA,RA]:
            p = get_pt(lm,k_,w,h)
            cv2.circle(img, p, 6, YELLOW, -1)
            cv2.circle(img, p, 8, WHITE, 2)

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

        print("Ready! Press m for menu, q to quit")

        while True:
            ok, cf = self.cap.read()
            if ok and cf is not None and cf.size > 0:
                frame = cf
            h, w, _ = frame.shape

            # FPS
            fps_n += 1
            if time.time() - fps_t > 1:
                fps_val = fps_n / (time.time() - fps_t)
                fps_t = time.time()
                fps_n = 0

            # 姿态检测
            self.mp_ts += 33
            result = None
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.mp_ts)
            except:
                pass

            # 骨骼 + 分析
            if result and result.pose_landmarks and len(result.pose_landmarks) > 0:
                lm = result.pose_landmarks[0]
                self.draw_skeleton(frame, lm, w, h)

                # 角度
                rs = get_pt(lm,RS,w,h); re_ = get_pt(lm,RE,w,h); rw = get_pt(lm,RW,w,h)
                ls = get_pt(lm,LS,w,h); le = get_pt(lm,LE,w,h); lw = get_pt(lm,LW,w,h)
                lh = get_pt(lm,LH,w,h); rh = get_pt(lm,RH,w,h)
                lk = get_pt(lm,LK,w,h); rk = get_pt(lm,RK,w,h)
                la = get_pt(lm,LA,w,h); ra = get_pt(lm,RA,w,h)

                r_ang = ang(rs, re_, rw)
                lka = ang(lh, lk, la); rka = ang(rh, rk, ra)
                avg_knee = (lka + rka) / 2

                # 挥拍
                speed = abs(rw[0] - self.prev_wx) if self.prev_wx is not None else 0
                self.prev_wx = rw[0]
                if speed > 150:
                    if not self.in_swing:
                        self.swing_count += 1
                        self.in_swing = True
                else:
                    self.in_swing = False

                # 步伐
                cx_ = (lh[0]+rh[0])//2; cy_ = (lh[1]+rh[1])//2
                self.center_hist.append((cx_, cy_))
                if self.prev_cy is not None:
                    if abs(cy_ - self.prev_cy) > 5:
                        if not self.bounced:
                            self.steps += 1
                            self.bounced = True
                    else:
                        self.bounced = False
                self.prev_cy = cy_
                mv = 0
                if len(self.center_hist) >= 2:
                    p_, c_ = self.center_hist[-2], self.center_hist[-1]
                    mv = math.hypot(c_[0]-p_[0], c_[1]-p_[1])

                # 标准
                e_lo = e_hi = k_lo = k_hi = None
                if self.selected:
                    if self.selected["e"]: e_lo, e_hi = self.selected["e"]
                    if self.selected["k"]: k_lo, k_hi = self.selected["k"]

                sc, clr, st = score_elbow(r_ang, e_lo, e_hi)
                fc, fclr, fst = score_knee(avg_knee, k_lo, k_hi)

                # 肘部角度弧线
                a1 = int(math.degrees(math.atan2(rs[1]-re_[1], rs[0]-re_[0])))
                a2 = int(math.degrees(math.atan2(rw[1]-re_[1], rw[0]-re_[0])))
                cv2.ellipse(frame, re_, (30,30), 0, a1, a2, clr, 2)
                cv2.putText(frame, f"{int(r_ang)}", (re_[0]+5, re_[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, clr, 2)

                # 重心
                if self.mode in (2,3):
                    cv2.circle(frame, (cx_,cy_), 10, RED, -1)
                    cv2.circle(frame, (cx_,cy_), 15, WHITE, 2)

                # 训练面板
                if self.state == "train":
                    # 挥拍
                    if self.mode in (1,3):
                        cv2.rectangle(frame, (10,10), (280,150), DARK, -1)
                        cv2.rectangle(frame, (10,10), (280,150), BLUE, 2)
                        cv2.putText(frame, "Swing", (20,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLUE, 2)
                        std = f"{e_lo}-{e_hi}" if e_lo else "Gen"
                        cv2.putText(frame, f"Elbow: {int(r_ang)} deg [{std}]", (20,55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, clr, 1)
                        cv2.putText(frame, f"Score: {sc}/100  {st}", (20,75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, clr, 1)
                        cv2.putText(frame, f"Swings: {self.swing_count}  Speed: {int(speed)}", (20,95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
                        # 进度条
                        cv2.rectangle(frame, (20,115), (260,125), (60,60,60), -1)
                        bw = int(240 * sc / 100)
                        if bw > 0: cv2.rectangle(frame, (20,115), (20+bw,125), clr, -1)
                        cv2.rectangle(frame, (20,115), (260,125), WHITE, 1)

                    # 步伐
                    if self.mode in (2,3):
                        yo = 160 if self.mode == 3 else 10
                        cv2.rectangle(frame, (10,yo), (280,yo+130), DARK, -1)
                        cv2.rectangle(frame, (10,yo), (280,yo+130), GREEN, 2)
                        cv2.putText(frame, "Footwork", (20,yo+22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
                        std = f"{k_lo}-{k_hi}" if k_lo else "Gen"
                        cv2.putText(frame, f"Knee: {int(avg_knee)} deg [{std}]", (20,yo+45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fclr, 1)
                        cv2.putText(frame, f"Score: {fc}/100  {fst}", (20,yo+65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fclr, 1)
                        cv2.putText(frame, f"Steps: {self.steps}  Move: {int(mv)}", (20,yo+85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
                        # 进度条
                        cv2.rectangle(frame, (20,yo+105), (260,yo+115), (60,60,60), -1)
                        bw = int(240 * fc / 100)
                        if bw > 0: cv2.rectangle(frame, (20,yo+105), (20+bw,yo+115), fclr, -1)
                        cv2.rectangle(frame, (20,yo+105), (260,yo+115), WHITE, 1)

                    # 右侧评分条
                    bx = w - 70
                    cv2.rectangle(frame, (bx,50), (bx+35,250), DARK, -1)
                    fh = int(200 * sc / 100)
                    if fh > 0: cv2.rectangle(frame, (bx, 250-fh), (bx+35, 250), clr, -1)
                    if e_lo and e_hi:
                        g_lo = max(0, (e_lo-80)/120); g_hi = min(1, (e_hi-80)/120)
                        gy_lo = 250 - int(200*g_hi); gy_hi = 250 - int(200*g_lo)
                        cv2.rectangle(frame, (bx-2,gy_lo), (bx+37,gy_hi), GREEN, 2)
                    cv2.rectangle(frame, (bx,50), (bx+35,250), WHITE, 2)
                    cv2.putText(frame, str(sc), (bx+2,45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 2)

                    # 当前动作名
                    if self.selected:
                        txt = f">> {self.selected['name']} <<"
                        cv2.putText(frame, txt, (w//2-60, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 2)
                        # 中文名
                        frame = self.render_cn(frame, w//2-60, h-40, self.selected["name"], self.ft_m, (255,230,80))

            # 菜单
            if self.state == "menu":
                if self.menu_dirty or self.menu_cache is None or self.menu_cache.shape[:2] != (h, w):
                    self.menu_cache = self.build_menu(w, h)
                    self.menu_dirty = False
                # 混合
                cv2.addWeighted(self.menu_cache, 0.85, frame, 0.15, 0, frame)

            # 状态栏
            nm = {1:"Swing",2:"Footwork",3:"Both"}
            cv2.putText(frame, f"FPS:{int(fps_val)} | {nm[self.mode]} | m=menu f=full q=quit", (10, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, GRAY, 1)

            cv2.imshow(self.win, frame)

            # 按键
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q') or k == 27:
                break
            elif k == ord('f'):
                self.fullscreen = not self.fullscreen
                prop = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(self.win, cv2.WND_PROP_FULLSCREEN, prop)
            elif k == ord('m'):
                self.state = "menu" if self.state != "menu" else "train"
                self.menu_dirty = True
            elif k == ord('s'):
                fn = f"badminton_{int(time.time())}.png"
                cv2.imwrite(fn, frame)
                print(f"Saved: {fn}")
            elif k == ord('r'):
                self.swing_count = 0; self.steps = 0; self.prev_wx = None; self.prev_cy = None
                self.center_hist.clear()
                print("Reset")
            elif k == 13 or k == 10:  # Enter
                if self.selected and self.state == "menu":
                    self.state = "train"
                    self.menu_dirty = True
                    print(f"Training: {self.selected['name']}")
            elif k == ord('0'):
                self.selected = None
                self.state = "train"
                self.menu_dirty = True
                print("Cleared")
            elif self.state == "menu" and ord('0') <= k <= ord('9'):
                now = time.time()
                if now - self.num_time > 1.5:
                    self.num_buf = ""
                self.num_time = now
                self.num_buf += chr(k)
                self.menu_dirty = True
                try:
                    n = int(self.num_buf)
                    if 1 <= n <= len(SKILLS):
                        self.selected = SKILLS[n-1]
                        if n >= 10 or len(self.num_buf) >= 2:
                            self.num_buf = ""
                        print(f"Selected: {self.selected['name']}")
                except:
                    pass
            elif self.state == "train" and ord('1') <= k <= ord('3'):
                self.mode = k - ord('0')
                print(f"Mode: {nm[self.mode]}")

        landmarker.close()
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"Done! Swings:{self.swing_count} Steps:{self.steps}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    a = ap.parse_args()
    App(cam=a.camera, video=a.video).run()

if __name__ == "__main__":
    main()
