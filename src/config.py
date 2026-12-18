"""项目全局配置：路径与绘图风格。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, REPORTS, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# 品牌色
C_MAIN = "#2E5E8C"
C_ALERT = "#C0504D"
C_GRAY = "#8C8C8C"
PALETTE = ["#2E5E8C", "#4F81BD", "#9BBB59", "#C0504D", "#8064A2", "#4BACC6"]

FIG_DPI = 150