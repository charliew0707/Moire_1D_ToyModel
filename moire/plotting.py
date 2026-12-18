"""
plotting.py  --  one shared black-and-white figure style
Author: Charlie Wade, MS CCNY
"""
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns

# distinguishable without colour: marker + linestyle + grey level
MARKERS = ["o", "s", "^", "D", "v"]
LINES = ["-", "--", ":", "-."]
GREYS = ["black", "0.35", "0.6"]


def set_style():
    sns.set_theme(style="ticks", context="paper", font_scale=1.15,
                  rc={"axes.grid": False, "figure.dpi": 150, "savefig.dpi": 300,
                      "axes.spines.top": False, "axes.spines.right": False,
                      "legend.frameon": False, "font.family": "serif",
                      "mathtext.fontset": "cm"})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)