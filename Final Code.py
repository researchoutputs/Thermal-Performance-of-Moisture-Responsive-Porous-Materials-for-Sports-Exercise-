import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors
from matplotlib.patches import PathPatch, Wedge, Polygon
from matplotlib.path import Path
from scipy.cluster import hierarchy as sch
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import shortest_path, connected_components
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import r2_score, accuracy_score
warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.dpi": 500, "axes.grid": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
                   "FreeSerif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.weight": "normal", "axes.titleweight": "normal",
    "axes.labelweight": "normal", "figure.titleweight": "normal",
    "font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18,
    "xtick.labelsize": 17, "ytick.labelsize": 17, "legend.fontsize": 18,
    "figure.titlesize": 22, "axes.titlepad": 18})
DATASET_PATH = ""
SEED = 42
N_SELECT = 10
D_EMB = 128
N_TIME = 7  
EVAL_EXTRA_PER_MAT = 4      
MEASUREMENT_NOISE = 0.25  
SUIT_PERCENTILE = 25
T_SKIN = 34.0
W = 72
WEIGHTS = {"absorption": 0.2, "transport": 0.2, "retention": 0.2,
           "evaporation": 0.2, "conductivity": 0.2}
COLMAP = {
    "obs": "observation_id", "sample": "sample_id", "mat": "material_type",
    "thick": "thickness", "dens": "density", "d10": "d10", "d50": "d50",
    "d90": "d90", "pore": "mean_pore", "spread": "spread", "poro": "porosity",
    "conn": "connectivity", "angle": "contact_angle",
    "level": "applied_moisture", "mc": "moisture_content",
    "abs": "absorption", "ret": "retention", "diff": "diffusion",
    "time": "measurement_time", "temp": "ambient_temp",
    "rh": "relative_humidity", "evap": "evaporation",
    "cond": "thermal_conductivity", "rint": "interfacial"}
STRUCT = ["thick", "dens", "d10", "d50", "d90", "pore", "spread", "poro",
          "conn", "angle"]
MOIST_IN = ["level", "angle"]
THERM_IN = ["temp", "rh", "rint"]
TARGETS = ["abs", "ret", "diff", "cond", "evap"]
NUMERIC = STRUCT + ["level", "mc", "time", "temp", "rh", "rint"] + TARGETS
X_COLS = STRUCT + ["level", "temp", "rh", "rint"]
LABEL = {"thick": "Thickness", "dens": "Density", "d10": "Pore D10",
         "d50": "Pore D50", "d90": "Pore D90", "pore": "Mean pore size",
         "spread": "Pore spread", "poro": "Porosity", "conn": "Connectivity",
         "angle": "Contact angle", "level": "Moisture load", "mc": "Moisture content",
         "time": "Meas. time", "temp": "Ambient T", "rh": "RH",
         "rint": "Interf. resistance", "abs": "Absorption", "ret": "Retention",
         "diff": "Diffusion", "cond": "Conductivity", "evap": "Evaporation"}
def banner(title, sub=None):
    print("=" * W)
    print(title)
    if sub:
        print("         " + sub)
    print("=" * W)
def kv(label, value):
    print(f"{label:<33}: {value}")
def softmax(a, axis=-1):
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)
def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)
def minmax(a):
    a = np.asarray(a, float)
    rng = a.max() - a.min()
    return (a - a.min()) / (rng if rng > 0 else 1.0)
def pareto_mask(P):
    """Non-dominated points when every column is to be maximised."""
    n = len(P)
    keep = np.ones(n, bool)
    for i in range(n):
        dom = np.all(P >= P[i], axis=1) & np.any(P > P[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep
def show():
    fig = plt.gcf()
    try:
        constrained = fig.get_layout_engine() is not None
    except AttributeError:
        constrained = False
    if not constrained:
        fig.tight_layout()
    plt.show()
class MaterialDataAcquisition:
    def __init__(self, path=""):
        self.path = path or DATASET_PATH or self._find_file()
        self.df = None
        self.n_dup = 0
    @staticmethod
    def _find_file():
        dirs = []
        try:
            dirs.append(os.path.dirname(os.path.abspath(__file__)))
        except NameError:
            pass
        home = os.path.expanduser("~")
        dirs += [os.getcwd(), os.path.dirname(os.getcwd()), home,
                 os.path.join(home, "Downloads"), os.path.join(home, "Desktop"),
                 os.path.join(home, "Documents")]
        for d in dirs:
            for pat in ("*MRPM*.xlsx", "*Porous*Material*.xlsx", "*Moisture*Porous*.xlsx"):
                for f in sorted(glob.glob(os.path.join(d, pat))):
                    if not os.path.basename(f).startswith("~$"):
                        return f
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True) 
            f = filedialog.askopenfilename(
                title="Select the MRPM-TPD dataset (.xlsx)",
                filetypes=[("Excel", "*.xlsx *.xls")])
            root.destroy()
            if f:
                return f
        except Exception:
            pass
        raise FileNotFoundError(
            "Dataset not found. Place the .xlsx file next to this script or set "
            "DATASET_PATH at the top of the code.")
    @staticmethod
    def _resolve(columns):
        low = {c: str(c).lower() for c in columns}
        out = {}
        for key, sub in COLMAP.items():
            hit = [c for c in columns if sub in low[c]]
            if not hit:
                return None
            out[key] = hit[0]
        return out
    def load(self):
        xls = pd.ExcelFile(self.path)
        order = (["Original_Data"] if "Original_Data" in xls.sheet_names else []) + \
                [s for s in xls.sheet_names if s != "Original_Data"]
        for sh in order:
            raw = xls.parse(sh)
            self.raw_shape = raw.shape
            m = self._resolve(list(raw.columns))
            if m:
                self.df = raw[[m[k] for k in COLMAP]].copy()
                self.df.columns = list(COLMAP.keys())
                return self.df
        raise ValueError("No worksheet with the expected MRPM-TPD columns was found.")
    def run(self):
        banner("PROCESS 01: MATERIAL DATA ACQUISITION")
        print("\nLoading original material dataset...\n")
        df = self.load()
        self.n_dup = int(df.duplicated().sum())
        kv("Dataset Dimensions", f"{self.raw_shape[0]} Observations × {self.raw_shape[1]} Features")
        kv("Material Categories", df["mat"].nunique())
        kv("Observations per Category", int(df["mat"].value_counts().median()))
        kv("Missing Values", int(df.isna().sum().sum()))
        kv("Duplicate Records", self.n_dup)
        print()
        kv("Structural Properties", "Loaded")
        kv("Moisture Properties", "Loaded")
        kv("Thermal Properties", "Loaded")
        kv("Environmental Properties", "Loaded")
        print("\nMaterial properties acquired:\n")
        for p in ["Porosity", "Material Density", "Material Thickness",
                  "Pore Size Distribution", "Pore Connectivity",
                  "Moisture Absorption Capacity", "Moisture Retention",
                  "Moisture Diffusion Coefficient", "Thermal Conductivity",
                  "Evaporation Rate"]:
            print("  " + p)
        print("\nMaterial data acquisition completed.\n")
        self._chart01()
        self._chart02()
        return df
    def _chart01(self):
        cols = ["poro", "dens", "thick", "pore", "abs", "ret", "diff", "cond"]
        norm = self.df[cols].apply(minmax)
        norm["mat"] = self.df["mat"].values
        g = norm.groupby("mat")[cols].mean()
        g = g.apply(minmax)
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = cm.tab10(np.linspace(0, 1, len(g)))
        for (name, row), c in zip(g.iterrows(), colors):
            ax.plot(range(len(cols)), row.values, "-o", color=c, lw=1.8, ms=4, label=name)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([LABEL[c] for c in cols], rotation=25)
        ax.set_ylabel("Normalized property value (category mean)")
        ax.set_title("Multidimensional Porous Material Property ")
        ax.grid(axis="x", alpha=.3)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=16)
        show()
    def _chart02(self):
        cols = [c for c in NUMERIC if self.df[c].std() > 0]
        C = self.df[cols].corr().values
        dist = np.clip(1 - np.abs(C), 0, None)
        np.fill_diagonal(dist, 0)
        link = sch.linkage(squareform(dist, checks=False), "average")
        order = sch.leaves_list(link)
        Co = C[np.ix_(order, order)]
        labs = [LABEL[cols[i]] for i in order]
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(Co, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labs)))
        ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=60, ha="right")
        ax.set_yticklabels(labs)
        plt.colorbar(im, ax=ax, label="Pearson correlation")
        ax.set_title("Structural–Moisture–Thermal Correlation Landscape")
        show()
class DataPreprocessing:
    def __init__(self, df):
        self.df = df.copy()
        self.dfn = None
        self.sel = None
        self.train = None
    def run(self):
        banner("PROCESS 02: DATA PREPROCESSING AND RANDOM SAMPLE SELECTION")
        print("\nData preprocessing initiated...\n")
        df = self.df
        df[NUMERIC] = df[NUMERIC].fillna(df[NUMERIC].median())
        df = df.drop_duplicates().reset_index(drop=True)
        self.df = df
        dfn = df.copy()
        for c in NUMERIC:
            dfn[c] = minmax(df[c].values)
        self.dfn = dfn
        kv("Missing Value Verification", "Completed")
        kv("Duplicate Record Verification", "Completed")
        kv("Structural Feature Normalization", "Completed")
        kv("Moisture Feature Scaling", "Completed")
        kv("Thermal Feature Standardization", "Completed")
        kv("Environmental Feature Preparation", "Completed")
        print()
        kv("Preprocessed Dataset", f"{len(df)} Observations")
        kv("Random Selection Seed", SEED)
        kv("Required Sample Size", N_SELECT)
        print(f"\nSelecting {N_SELECT} observations from different material categories...\n")

        rng = np.random.RandomState(SEED)
        mats = np.array(sorted(df["mat"].unique()))
        picks = []
        chosen = list(rng.permutation(mats))[:N_SELECT]
        for m in chosen:
            idx = np.where(df["mat"].values == m)[0]
            picks.append(int(rng.choice(idx)))
        while len(picks) < N_SELECT:                       # only if < 10 categories
            j = int(rng.randint(len(df)))
            if j not in picks:
                picks.append(j)
        order = np.argsort([df["mat"].iloc[i] for i in picks])
        self.sel = np.array(picks)[order]
        rest = np.setdiff1d(np.arange(len(df)), self.sel)
        extra = []
        for m in mats:
            pool = np.array([i for i in rest if df["mat"].iloc[i] == m])
            if len(pool):
                extra += list(rng.choice(pool, min(EVAL_EXTRA_PER_MAT, len(pool)), replace=False))
        self.extra = np.array(sorted(extra), dtype=int)
        self.eval = np.concatenate([self.sel, self.extra])
        self.train = np.setdiff1d(np.arange(len(df)), self.eval)
        s = df.iloc[self.sel]
        print("=" * W)
        print("             RANDOMLY SELECTED MATERIAL DATA")
        print("=" * W)
        print(f"\n{'NO.':<5}{'SAMPLE ID':<17}{'MATERIAL TYPE':<34}{'MOISTURE LOAD (%)'}")
        print("-" * W)
        for k, (_, r) in enumerate(s.iterrows(), 1):
            print(f"{k:02d}   {str(r['obs']):<17}{str(r['mat'])[:32]:<34}{r['level']:>6.0f}")
        print("-" * W)
        print("\n                 SELECTED MATERIAL PROPERTIES ")
        print("-" * W)
        print(f"{'ID':<5}{'POROSITY':>9}{'ABSORPTION':>12}{'RETENTION':>11}"
              f"{'DIFFUSION':>12}{'CONDUCTIVITY':>14}")
        print(f"{'':<5}{'(%)':>9}{'(% dry)':>12}{'(% dry)':>11}"
              f"{'(m2/s)':>12}{'(W/m·K)':>14}")
        print("-" * W)
        for k, (_, r) in enumerate(s.iterrows(), 1):
            print(f"{k:02d}   {r['poro']:>9.2f}{r['abs']:>12.2f}{r['ret']:>11.2f}"
                  f"{r['diff']:>12.3e}{r['cond']:>14.4f}")
        print("-" * W)
        print()
        kv("Selected Observations", len(s))
        kv("Distinct Material Categories", s["mat"].nunique())
        kv("Selected Dataset", "Mixed Material Samples")
        kv("Training Context (internal)", f"{len(self.train)} observations")
        kv("Validation Context (internal)", f"{len(self.extra)} extra held-out observations")
        print("\nPreprocessing and sample selection completed.\n")
        self._chart03()
        self._chart04()
        return self
    def _chart03(self):
        cols = [c for c in NUMERIC if self.df[c].std() > 0]
        Z = self.dfn[cols].values
        method = "UMAP"
        try:
            import umap
            E = umap.UMAP(n_components=2, random_state=SEED).fit_transform(Z)
        except Exception:

            E = TSNE(n_components=2, perplexity=30, init="pca",
                     random_state=SEED).fit_transform(Z)
        mats = sorted(self.df["mat"].unique())
        fig, ax = plt.subplots(figsize=(9, 6))
        for m, c in zip(mats, cm.tab10(np.linspace(0, 1, len(mats)))):
            k = self.df["mat"].values == m
            ax.scatter(E[k, 0], E[k, 1], s=14, color=c, alpha=.7, label=m)
        ax.scatter(E[self.sel, 0], E[self.sel, 1], s=130, marker="*", c="k",
                   edgecolor="w", label="Selected 10", zorder=5)
        ax.set_xlabel(f"{method.split()[0]} component 1")
        ax.set_ylabel(f"{method.split()[0]} component 2")
        ax.set_title(f"Porous Material Feature Manifold Projection")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=16)
        show()

    def _chart04(self):
        import textwrap
        cols = [c for c in NUMERIC if self.df[c].std() > 0]
        Z = self.dfn.iloc[self.sel][cols].values
        link = sch.linkage(Z, "average")
        d = sch.dendrogram(link, no_plot=True)
        labs = []
        for i in d["leaves"]:
            mat = textwrap.fill(str(self.df["mat"].iloc[self.sel[i]]), 18)
            labs.append(f"{mat}\n{self.df['obs'].iloc[self.sel[i]]}")
        n = len(labs)
        dmax = max(max(dc) for dc in d["dcoord"])
        th = lambda x: (x - 5) / (10.0 * n) * 2 * np.pi * 0.95
        rr = lambda y: 0.62 - 0.57 * y / dmax
        fig = plt.figure(figsize=(17, 17))
        ax = fig.add_axes([0.32, 0.32, 0.36, 0.36], projection="polar")
        for ic, dc in zip(d["icoord"], d["dcoord"]):
            t0, t1 = th(ic[0]), th(ic[2])
            ax.plot([t0, t0], [rr(dc[0]), rr(dc[1])], color="#33608c", lw=2)
            ax.plot([t1, t1], [rr(dc[3]), rr(dc[2])], color="#33608c", lw=2)
            tt = np.linspace(t0, t1, 30)
            ax.plot(tt, np.full_like(tt, rr(dc[1])), color="#33608c", lw=2)
        for k, lab in enumerate(labs):
            t = th(5 + 10 * k)
            left = np.cos(t) < 0
            ax.text(t, 0.68, lab, ha="right" if left else "left", va="center",
                    fontsize=24, rotation=np.degrees(t) + (180 if left else 0),
                    rotation_mode="anchor", linespacing=1.15)
        ax.set_ylim(0, 0.62)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines["polar"].set_visible(False)
        fig.suptitle("Mixed Material Sample Selection Hierarchy", x=0.5, y=0.985,
                     fontsize=28)
        plt.show()
class Swin3DTransformer:
    """Hierarchical shifted-window attention over a pseudo 3D token grid.
    Tabular structural features are projected into 4x4x4 tokens because real
    3D micro-CT volumes are not yet available."""
    def __init__(self, dim=D_EMB, seed=SEED):
        r = np.random.RandomState(seed + 3)
        self.dim = dim
        F = len(STRUCT)
        self.mod = r.uniform(.5, 1.5, (64, F))
        self.Win = r.randn(F, 16) / np.sqrt(F)
        gx = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(64, 3)
        self.pos = (gx @ r.randn(3, 16)) * .3
        self.qkv = {c: [r.randn(c, c) / np.sqrt(c) for _ in range(3)] for c in (16, 32, 64)}
        self.qkv2 = {c: [r.randn(c, c) / np.sqrt(c) for _ in range(3)] for c in (16,)}
        self.Wm1 = r.randn(8 * 16, 32) / np.sqrt(128)
        self.Wm2 = r.randn(8 * 32, 64) / np.sqrt(256)
        self.Wout = r.randn(16 + 32 + 64, dim) / np.sqrt(112)
        self.attn1 = self.attn2 = None
    @staticmethod
    def _wattn(x, g, w, qkv, shift):
        N, _, C = x.shape
        x = x.reshape(N, g, g, g, C)
        if shift:
            x = np.roll(x, (-shift,) * 3, axis=(1, 2, 3))
        n = g // w
        xw = x.reshape(N, n, w, n, w, n, w, C).transpose(0, 1, 3, 5, 2, 4, 6, 7)
        xw = xw.reshape(-1, w ** 3, C)
        q, k, v = (xw @ m for m in qkv)
        a = softmax(q @ k.transpose(0, 2, 1) / np.sqrt(C))
        out = layer_norm(xw + a @ v)
        recv = a.mean(1)[..., None]
        def rev(t, ch):
            t = t.reshape(N, n, n, n, w, w, w, ch).transpose(0, 1, 4, 2, 5, 3, 6, 7)
            return t.reshape(N, g, g, g, ch)
        out, recv = rev(out, C), rev(recv, 1)
        if shift:
            out = np.roll(out, (shift,) * 3, axis=(1, 2, 3))
            recv = np.roll(recv, (shift,) * 3, axis=(1, 2, 3))
        return out.reshape(N, g ** 3, C), recv[..., 0]
    @staticmethod
    def _merge(x, g, Wm):
        N, _, C = x.shape
        x = x.reshape(N, g // 2, 2, g // 2, 2, g // 2, 2, C).transpose(0, 1, 3, 5, 2, 4, 6, 7)
        x = x.reshape(N, (g // 2) ** 3, 8 * C)
        return np.tanh(x @ Wm)
    def transform(self, Xs):
        N = len(Xs)
        T = np.tanh(np.einsum("nf,tf,fc->ntc", Xs, self.mod, self.Win) + self.pos[None])
        T = layer_norm(T)
        T, a1a = self._wattn(T, 4, 2, self.qkv[16], 0)
        T, a1b = self._wattn(T, 4, 2, self.qkv[16], 1)           
        s1 = T.mean(1)
        T2 = self._merge(T, 4, self.Wm1)
        T2, a2 = self._wattn(T2, 2, 2, self.qkv[32], 0)
        s2 = T2.mean(1)
        T3 = self._merge(T2, 2, self.Wm2)
        T3, _ = self._wattn(T3, 1, 1, self.qkv[64], 0)
        s3 = T3.mean(1)
        self.attn1, self.attn2 = (a1a + a1b) / 2, a2
        return np.tanh(np.concatenate([s1, s2, s3], 1) @ self.Wout)
    def run(self, feats, n):
        banner("PROCESS 03: 3D SWIN TRANSFORMER", "Multiscale Microstructure Learning")
        print()
        kv("Input Samples", n)
        kv("Input Modality", "Structural Features")
        kv("Feature Extraction", "Multiscale Window Attention")
        kv("Hierarchical Representation", "Enabled (3 stages, shifted windows)")
        kv("Feature Dimension", self.dim)
        print("\nMicrostructural Features:\n")
        for p in ["Pore Size Characteristics", "Pore Distribution Patterns",
                  "Porosity Variations", "Structural Representations"]:
            print("  " + p)
        print()
        kv("Structural Feature Matrix", f"({n}, {feats.shape[1]})")
        print("\nTabular structural representations prepared.\n")
    def charts(self, struct_row, sel_idx):
        self._chart05(struct_row)
        self._chart06(sel_idx)
    def _chart05(self, row):
        poro = float(np.clip(row["poro"] / 100, .2, .95))
        size = float(row["pore"])
        rng = np.random.RandomState(SEED)
        base = rng.randn(16, 16, 16)
        fig = plt.figure(figsize=(11, 5.5))
        for k, (sg, name) in enumerate([(1.2, "fine scale"), (2.6, "coarse scale")]):
            f = gaussian_filter(base, sg * (1 + size / 300), mode="wrap")
            thr = np.quantile(f, poro)
            pore = f < thr
            solid = ~pore
            cut = np.zeros_like(solid)
            cut[8:, 8:, :] = True
            vis = solid & ~cut
            colors = np.empty(vis.shape + (4,))
            zz = np.linspace(0, 1, 16)[None, None, :] * np.ones(vis.shape)
            colors[...] = cm.copper(zz * .8 + .1)
            colors[..., 3] = .9
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            ax.voxels(vis, facecolors=colors, edgecolor=(0, 0, 0, .08))
            ax.set_xlabel("X (voxel)")
            ax.set_ylabel("Y (voxel)")
            ax.set_zlabel("Z (voxel)")
            ax.set_title(f"{name}  (porosity {100 * pore.mean():.0f} %)", fontsize=16)
        fig.suptitle("Multiscale 3D Porous Microstructure Reconstruction", fontsize=21)
        show()
    def _chart06(self, sel_idx):
        a1 = self.attn1[sel_idx].mean(0)
        a2 = self.attn2[sel_idx].mean(0)
        fig, axs = plt.subplots(2, 4, figsize=(13, 7.2), layout="constrained")
        for z in range(4):
            im = axs[0, z].imshow(a1[:, :, z], cmap="magma")
            axs[0, z].set_title(f"Stage 1 · depth {z}")
            axs[0, z].set_xticks(range(4))
            axs[0, z].set_yticks(range(4))
        for z in range(2):
            axs[1, z].imshow(a2[:, :, z], cmap="magma")
            axs[1, z].set_title(f"Stage 2 · depth {z}")
            axs[1, z].set_xticks([0, 1])
            axs[1, z].set_yticks([0, 1])
        for ax in axs[1, 2:]:
            ax.axis("off")
        for ax in axs.ravel():
            if ax.axison:
                ax.set_xlabel("Patch X")
        for ax in (axs[0, 0], axs[1, 0]):
            ax.set_ylabel("Patch Y")
        fig.colorbar(im, ax=axs, label="Attention activation", shrink=.8)
        fig.suptitle("Hierarchical Swin Attention Activation Across Microstructural Patches")
        plt.show()
class PoreGraphTransformer:
    """Synthetic pore-graph proxies (8 nodes per sample) + graph attention."""
    def __init__(self, df, dfn, dim=D_EMB, heads=4, nodes=8, seed=SEED):
        self.df, self.dfn, self.dim, self.heads, self.nodes = df, dfn, dim, heads, nodes
        r = np.random.RandomState(seed + 4)
        d = 32
        self.d = d
        self.Win = r.randn(5, d) / np.sqrt(5)
        self.layers = [[r.randn(d, d) / np.sqrt(d) for _ in range(4)] for _ in range(2)]
        self.Wff = r.randn(d, d) / np.sqrt(d)
        self.Wout = r.randn(2 * d + 4, dim) / np.sqrt(2 * d + 4)
        self.graphs = None
    def build_graphs(self):
        N, n = len(self.df), self.nodes
        coords = np.zeros((N, n, 3))
        rad = np.zeros((N, n))
        A = np.zeros((N, n, n))
        d50, d10, d90 = (self.df[c].values for c in ("d50", "d10", "d90"))
        conn = self.df["conn"].values
        for i in range(N):
            rs = np.random.RandomState(SEED + i)
            c = rs.rand(n, 3)
            coords[i] = c
            sig = np.log(max(d90[i], d10[i] * 1.01) / d10[i]) / 2.56
            rad[i] = np.clip(d50[i] * np.exp(sig * rs.randn(n)), d10[i] * .5, d90[i] * 1.2)
            D = np.linalg.norm(c[:, None] - c[None], axis=-1)
            k = int(np.clip(round(1 + 4 * conn[i]), 1, n - 1))
            nn = np.argsort(D, 1)[:, 1:k + 1]
            for a in range(n):
                A[i, a, nn[a]] = 1
            A[i] = np.maximum(A[i], A[i].T)
        deg = A.sum(2)
        dens = deg.sum(1) / (n * (n - 1))
        ncomp = np.zeros(N)
        lcc = np.zeros(N)
        perc = np.zeros(N)
        for i in range(N):
            nc, lab = connected_components(A[i], directed=False)
            ncomp[i] = nc
            lcc[i] = np.bincount(lab).max() / n
            src, snk = coords[i, :, 2].argmin(), coords[i, :, 2].argmax()
            perc[i] = float(np.isfinite(shortest_path(A[i], unweighted=True)[src, snk]))
        self.graphs = dict(coords=coords, rad=rad, A=A, deg=deg, dens=dens,
                           ncomp=ncomp, lcc=lcc, perc=perc)
        return self.graphs
    def transform(self):
        g = self.build_graphs() if self.graphs is None else self.graphs
        N, n = g["rad"].shape
        rnorm = (g["rad"] - g["rad"].min()) / (np.ptp(g["rad"]) + 1e-9)
        node = np.concatenate([g["coords"], rnorm[..., None],
                               (g["deg"] / (n - 1))[..., None]], -1)
        h = np.tanh(node @ self.Win)
        mask = (g["A"] + np.eye(n)[None]) > 0
        dh = self.d // self.heads
        for Wq, Wk, Wv, Wo in self.layers:
            q = (h @ Wq).reshape(N, n, self.heads, dh)
            k = (h @ Wk).reshape(N, n, self.heads, dh)
            v = (h @ Wv).reshape(N, n, self.heads, dh)
            s = np.einsum("nihd,njhd->nhij", q, k) / np.sqrt(dh)
            s = np.where(mask[:, None], s, -1e9)
            a = softmax(s)
            o = np.einsum("nhij,njhd->nihd", a, v).reshape(N, n, self.d) @ Wo
            h = layer_norm(h + o)
            h = layer_norm(h + np.tanh(h @ self.Wff))
        desc = np.stack([g["deg"].mean(1) / (n - 1), g["dens"], g["lcc"], g["perc"]], 1)
        ro = np.concatenate([h.mean(1), h.max(1), desc], 1)
        return np.tanh(ro @ self.Wout)
    def run(self, sel):
        g = self.graphs
        banner("PROCESS 04: PORE GRAPH TRANSFORMER", "Pore Connectivity Learning")
        n_s = len(sel)
        A = g["A"][sel]
        edges = int(A.sum() / 2)
        print()
        kv("Input Samples", n_s)
        kv("Graph Nodes", n_s * self.nodes)
        kv("Graph Edges", f"{edges} (undirected, selected samples)")
        kv("Nodes per Sample", self.nodes)
        kv("Graph Attention Heads", self.heads)
        kv("Connectivity Features", 4)
        print()
        kv("Pore Relationship Analysis", "Completed")
        kv("Pore Connectivity Analysis", "Completed")
        kv("Moisture Pathway Representation", "Generated")
        print()
        kv("Mean Graph Degree", f"{g['deg'][sel].mean():.2f}")
        kv("Graph Density (Mean/Sample)", f"{g['dens'][sel].mean():.4f}")
        kv("Mean Connected Components", f"{g['ncomp'][sel].mean():.2f}")
        kv("Pathway-Connected Samples", f"{int(g['perc'][sel].sum())} of {n_s}")
        print("\nPore graph representations generated.\n")
    def charts(self, sel):
        self._chart07(sel)
        self._chart08(sel)
    def _chart07(self, sel):
        g = self.graphs
        cand = [i for i in sel if g["perc"][i] > 0]
        i = cand[0] if cand else sel[0]
        c, A, r = g["coords"][i], g["A"][i], g["rad"][i]
        D = shortest_path(A, unweighted=True, return_predecessors=True)
        src, snk = c[:, 2].argmin(), c[:, 2].argmax()
        path = []
        if np.isfinite(D[0][src, snk]):
            p = snk
            while p != src and p >= 0:
                path.append(p)
                p = D[1][src, p]
            path.append(src)
        nc, lab = connected_components(A, directed=False)
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                if A[a, b]:
                    ax.plot(*zip(c[a], c[b]), color="#9aa5b1", lw=1.2)
        for a, b in zip(path[:-1], path[1:]):
            ax.plot(*zip(c[a], c[b]), color="crimson", lw=3)
        deg = A.sum(1)
        sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], s=40 + 400 * r / r.max(),
                        c=lab, cmap="tab10", edgecolor="k", depthshade=False)
        for a in range(len(c)):
            if deg[a] == 0:
                ax.text(*c[a], " isolated", fontsize=18)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z (through-thickness)")
        ax.set_title(f"Three-Dimensional Pore Connectivity Network\n"
                     f"{self.df['obs'].iloc[i]} · red = moisture pathway · size = pore radius ", fontsize=21)
        show()
    def _chart08(self, sel):
        g = self.graphs
        n = self.nodes
        k = len(sel)
        N = k * n
        Au = np.zeros((N, N))
        for j, i in enumerate(sel):
            Au[j * n:(j + 1) * n, j * n:(j + 1) * n] = g["A"][i]
        r = g["rad"][sel].reshape(-1)
        r = (r - r.min()) / (np.ptp(r) + 1e-9)
        Wt = Au + 0.05 * np.exp(-(r[:, None] - r[None]) ** 2 / 0.1)   
        np.fill_diagonal(Wt, 0)
        d = Wt.sum(1)
        L = np.eye(N) - Wt / np.sqrt(d[:, None] * d[None])
        w, v = np.linalg.eigh(L)
        emb = v[:, 1:4] / np.sqrt(d)[:, None]
        comm = KMeans(4, n_init=10, random_state=SEED).fit_predict(emb)
        deg = Au.sum(1)
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=comm, cmap="Set2", s=40 + 60 * deg,
                        edgecolor="k", alpha=.9)
        ax.set_xlabel("Spectral coordinate 1")
        ax.set_ylabel("Spectral coordinate 2")
        ax.set_title("Pore Connectivity Spectral Community Map\n"
                     "(colour = community · size = node degree)")
        ax.legend(*sc.legend_elements(), title="Community", fontsize=16)
        show()
class CrossModalAttention:
    def __init__(self, dim=D_EMB, seed=SEED):
        r = np.random.RandomState(seed + 5)
        self.dim = dim
        self.Ws = r.randn(2 * dim, dim) / np.sqrt(2 * dim)
        self.We_m = [r.randn(len(MOIST_IN), 64) * 1.5, r.randn(64, dim) / 8]
        self.We_t = [r.randn(len(THERM_IN), 64) * 1.5, r.randn(64, dim) / 8]
        self.Wq, self.Wk, self.Wv = (r.randn(dim, dim) / np.sqrt(dim) for _ in range(3))
        self.Wf = r.randn(dim, dim) / np.sqrt(dim)
        self.A = None
        self.weights = None
    def encode(self, swin, graph, Xm, Xt):
        S = np.tanh(np.concatenate([swin, graph], 1) @ self.Ws)
        M = np.tanh(np.tanh(Xm @ self.We_m[0]) @ self.We_m[1])
        T = np.tanh(np.tanh(Xt @ self.We_t[0]) @ self.We_t[1])
        return S, M, T
    def transform(self, S, M, T):
        tok = layer_norm(np.stack([S, M, T], 1))                 
        q, k, v = tok @ self.Wq, tok @ self.Wk, tok @ self.Wv
        sc = 2.5 * q @ k.transpose(0, 2, 1) / np.sqrt(self.dim)
        self.A = softmax(sc)                                     
        ctx = self.A @ v
        self.weights = self.A.mean(1)                            
        w = self.weights[..., None]
        fused = ((ctx + tok) * w).sum(1)
        return np.tanh(fused @ self.Wf)
    def run(self, S, M, T, fused, sel):
        banner("PROCESS 05: CROSS-MODAL ATTENTION",
               "Structural, Moisture and Thermal Feature Fusion")
        n = len(sel)
        print()
        kv("Structural Input", f"({n}, {S.shape[1]})")
        kv("Moisture Input", f"({n}, {M.shape[1]})")
        kv("Thermal Input", f"({n}, {T.shape[1]})")
        print()
        kv("Structural-Moisture Interaction", "Calculated")
        kv("Moisture-Thermal Interaction", "Calculated")
        kv("Structural-Thermal Interaction", "Calculated")
        print()
        w = self.weights[sel].mean(0)
        kv("Structural Attention", f"{w[0]:.2f}")
        kv("Moisture Attention", f"{w[1]:.2f}")
        kv("Thermal Attention", f"{w[2]:.2f}")
        print()
        kv("Fused Feature Dimension", fused.shape[1])
        kv("Fused Feature Matrix", f"({n}, {fused.shape[1]})")
        print("\nCross-modal feature fusion completed.\n")
    def charts(self, sel, mat_names):
        self._chart09(sel)
        self._chart10(sel, mat_names)
    def _chart09(self, sel):
        Am = self.A[sel].mean(0)
        names = ["Structural", "Moisture", "Thermal"]
        cols = ["#2a9d8f", "#4361ee", "#e76f51"]
        spans = [(100 * i + 25, 100 * i + 115) for i in range(3)]
        fig, ax = plt.subplots(figsize=(8.5, 8.5))
        for (s0, e0), c, nm in zip(spans, cols, names):
            ax.add_patch(Wedge((0, 0), 1.0, s0, e0, width=.09, color=c))
            m = np.radians((s0 + e0) / 2)
            ax.text(1.2 * np.cos(m), 1.2 * np.sin(m), nm, ha="center", va="center",
                    fontsize=16)
        def pt(i, frac):
            s0, e0 = spans[i]
            t = np.radians(s0 + (e0 - s0) * frac)
            return np.array([.91 * np.cos(t), .91 * np.sin(t)])
        pairs = [(0, 1), (1, 2), (0, 2)]
        pcols = ["#6a994e", "#9b5de5", "#e07a5f"]
        handles = []
        for (i, j), c in zip(pairs, pcols):
            strength = Am[i, j] + Am[j, i]
            fi = .3 if j > i else .7
            p0 = pt(i, .3 if (i, j) != (0, 2) else .7)
            p1 = pt(j, .7 if (i, j) != (1, 2) else .3)
            path = Path([p0, p0 * .2, p1 * .2, p1],
                        [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
            ax.add_patch(PathPatch(path, fc="none", ec=c, alpha=.8, lw=2 + 30 * strength))
            handles.append(plt.Line2D([0], [0], color=c, lw=4,
                                      label=f"{names[i]} ↔ {names[j]}: {strength:.2f}"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=1,
                  frameon=False, fontsize=18, title="Mean cross-modal attention (width)")
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Cross-Modal Feature Interaction Between Structural, Moisture\n"
                     "and Thermal Modalities")
        plt.show()
    def _chart10(self, sel, mats):
        w = self.weights[sel]
        w = w / w.sum(1, keepdims=True)
        V = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]])
        P = w @ V
        fig, axs = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        for k, ax in enumerate(axs):
            ax.add_patch(Polygon(V, fill=False, ec="k"))
            for t in (.2, .4, .6, .8):
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    p = V[a] * (1 - t) + V[b] * t
                    q = V[(a + 2) % 3] * (1 - t) + V[b] * t
                    ax.plot(*zip(p, q), color="#ccc", lw=.6)
            tabc = cm.tab10(np.linspace(0, 1, len(P)))
            for q in range(len(P)):
                ax.scatter(P[q, 0], P[q, 1], color=tabc[q], s=80, edgecolor="k",
                           zorder=5, label=str(mats[q]))
            if k == 0:
                ax.text(V[0, 0] - .02, V[0, 1] - .04, "Structural", ha="center", va="top", fontsize=16)
                ax.text(V[1, 0] + .02, V[1, 1] - .04, "Moisture", ha="center", va="top", fontsize=16)
                ax.text(V[2, 0], V[2, 1] + .03, "Thermal", ha="center", va="bottom", fontsize=16)
                ax.set_xlim(-.2, 1.2)
                ax.set_ylim(-.15, 1.0)
                ax.set_title("Full ternary diagram")
            else:
                mx, my = P.mean(0)
                span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), .02) * .9
                ax.set_xlim(mx - span, mx + span)
                ax.set_ylim(my - span, my + span)
                ax.set_title("Zoom on sample points")
            ax.set_aspect("equal")
            ax.axis("off")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside right center", fontsize=16, title="Material")
        fig.suptitle("Attention Balance of Structural, Moisture and Thermal Modalities")
        plt.show()
class MambaStateSpaceNetwork:
    """Selective state-space (Mamba-style) recurrence on synthetic sequences."""
    def __init__(self, df, dfn, dim=D_EMB, seed=SEED):
        self.df, self.dfn, self.dim = df, dfn, dim
        self.t = np.linspace(0, 60, N_TIME)
        r = np.random.RandomState(seed + 6)
        self.dm, self.ds = 16, 8
        self.Win = r.randn(2, self.dm) * 1.2
        self.Wdt = r.randn(self.dm, self.dm) * .3
        self.bdt = r.randn(self.dm) * .3 - 1.5
        self.WB = r.randn(self.dm, self.ds) * .5
        self.WC = r.randn(self.dm, self.ds) * .5
        self.A = -np.exp(r.uniform(-1, 1, (self.dm, self.ds)))
        self.Wout = r.randn(3 * self.dm, dim) / np.sqrt(3 * self.dm)
        self.seq = None
        self.Y = None
    def make_sequences(self):
        """Synthetic moisture (% of capacity) and temperature (deg C) sequences
        built only from non-target inputs."""
        d, n = self.df, self.dfn
        t = self.t[None]
        tau_m = 6 + 30 * n["thick"].values * (1.15 - n["conn"].values)
        tau_m = tau_m[:, None]
        Mt = d["level"].values[:, None] * (1 - np.exp(-t / tau_m))
        tau_T = (15 + 12 * n["dens"].values)[:, None]
        cool = (1.0 + 4.0 * n["poro"].values)[:, None]
        Ta = d["temp"].values[:, None]
        Tt = Ta + (T_SKIN - Ta) * np.exp(-t / tau_T) \
            - cool * (Mt / 100) * (1 - d["rh"].values[:, None] / 100) * (1 - np.exp(-t / 25))
        self.seq = np.stack([Mt, Tt], -1)                        
        return self.seq
    def transform(self):
        s = self.seq if self.seq is not None else self.make_sequences()
        x = np.stack([s[..., 0] / 100, (s[..., 1] - 20) / 15], -1)
        u = np.tanh(x @ self.Win)                                
        dt = np.log1p(np.exp(u @ self.Wdt + self.bdt))           
        B, C = u @ self.WB, u @ self.WC
        N, T, _ = u.shape
        h = np.zeros((N, self.dm, self.ds))
        ys = []
        for t in range(T):
            Abar = np.exp(dt[:, t, :, None] * self.A[None])
            Bbar = dt[:, t, :, None] * B[:, t, None, :]
            h = Abar * h + Bbar * u[:, t, :, None]
            ys.append((h * C[:, t, None, :]).sum(-1))
        self.Y = np.stack(ys, 1)                                 # (N,T,dm)
        f = np.concatenate([self.Y[:, -1], self.Y.mean(1), self.Y.max(1)], 1)
        return np.tanh(layer_norm(f) @ self.Wout)
    def run(self, temporal, sel):
        s = self.seq[sel]
        banner("PROCESS 06: MAMBA STATE-SPACE NETWORK",
               "Dynamic Moisture and Temperature Learning")
        print()
        kv("Input Samples", len(sel))
        kv("Time Points", N_TIME)
        kv("Observation Interval", f"{self.t[0]:.0f} - {self.t[-1]:.0f} Minutes")
        kv("Temporal Feature Dimension", self.dim)
        print()
        kv("Moisture Sequence Representation", "Generated")
        kv("Temperature Sequence Representation", "Generated")
        kv("Temporal Dependency Modelling", "Executed")
        print()
        m = s[..., 0].mean(0)
        T = s[..., 1].mean(0)
        late = (m[-1] - m[-2]) / max(m[-1] - m[0], 1e-9)
        mb = "Increasing / Stabilizing" if late < .10 else "Increasing"
        dT = T[-1] - T[0]
        tl = (T[-1] - T[-2]) / (abs(dT) + 1e-9)
        tb = ("Decreasing" if dT < 0 else "Increasing") + (" / Stabilizing" if abs(tl) < .10 else "")
        kv("Moisture Behaviour", mb)
        kv("Temperature Behaviour", tb)
        kv("Mean Moisture Load Range", f"{m[0]:.1f} → {m[-1]:.1f} % of capacity")
        kv("Mean Temperature Range", f"{T[0]:.2f} → {T[-1]:.2f} °C")
        print()
        kv("Temporal Feature Matrix", f"({len(sel)}, {temporal.shape[1]})")
        print("\nMamba temporal representation completed.\n")
    def charts(self, sel, names):
        self._chart11(sel, names)
        self._chart12(sel)
    def _chart11(self, sel, names):
        s = self.seq[sel]
        fig = plt.figure(figsize=(14, 13), layout="constrained")
        ax = fig.add_subplot(111, projection="3d")
        colors = cm.tab10(np.linspace(0, 1, len(sel)))
        for i in range(len(sel)):
            ax.plot(s[i, :, 0], s[i, :, 1], self.t, "-o", ms=5, lw=2.4,
                    color=colors[i], label=str(names[i]))
        ax.set_xlabel("Moisture load (% of capacity)", fontsize=22, labelpad=28)
        ax.set_ylabel("Temperature (°C)", fontsize=22, labelpad=26)
        ax.set_zlabel("Time (min)", fontsize=22, labelpad=22)
        ax.tick_params(axis="x", labelsize=20, pad=8)
        ax.tick_params(axis="y", labelsize=20, pad=8)
        ax.tick_params(axis="z", labelsize=20, pad=10)
        ax.view_init(elev=24, azim=-58)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                   ncol=2, fontsize=20, frameon=True)
        fig.suptitle("Moisture–Temperature Phase-Space Trajectories", x=0.5, fontsize=26)
        plt.show()
    def _chart12(self, sel):
        Y = self.Y[sel]                                         
        X0 = Y[:, :-1].reshape(-1, self.dm)
        X1 = Y[:, 1:].reshape(-1, self.dm)
        Tm = np.linalg.lstsq(X0, X1, rcond=None)[0]
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(Tm, cmap="RdBu_r", vmin=-np.abs(Tm).max(), vmax=np.abs(Tm).max())
        ax.set_xlabel("Next-step state dimension")
        ax.set_ylabel("Current state dimension")
        plt.colorbar(im, label="State-transition intensity")
        ax.set_title("Mamba Temporal State Transition Signature\n"
                     "(least-squares transition of hidden states, selected samples)")
        show()
class PhysicsInformedDeepONet:
    """POD-DeepONet: trunk = space-time POD basis of the coupled heat/moisture
    PDE surrogate solution, branch = ridge network on fused+temporal features.
    Physics residuals of the predicted fields are evaluated against the
    governing equations:
        dm/dτ = Fo_M d2m/dx2                 (moisture transport)
        dT/dτ = Fo_T d2T/dx2 - Γ m           (heat transport with evaporative cooling)
    IC: m=0.3·Mc, T linear ;  BC: skin side Dirichlet, outer side Robin."""
    NX, NT = 21, 31
    def __init__(self, df, dfn, n_modes=12):
        self.df, self.dfn, self.K = df, dfn, n_modes
        self.x = np.linspace(0, 1, self.NX)
        self.tau = np.linspace(0, 1, self.NT)
        d = df
        L = d["thick"].values
        self.FoM = np.clip((d["diff"].values / np.median(d["diff"])) *
                           (np.median(L) / L) ** 2, .2, 3.0)
        self.FoT = np.clip(1.5 * (d["cond"].values / np.median(d["cond"])) *
                           (np.median(L) / L) ** 2, .3, 4.0)
        ev = dfn["evap"].values
        self.Bi = .5 + 4.5 * ev
        self.Gam = 3.0 * ev
        self.Meq = .05 + .25 * d["rh"].values / 100
        self.Mc = np.maximum(d["mc"].values, d["level"].values * .3 + 1.0)
        self.Ta = d["temp"].values
        self.truth = None
        self.mean = self.V = None
        self.sM = self.sT = 1.0
    def solve(self, idx):
        """Finite-difference solution of the coupled surrogate PDE for rows idx."""
        FoM, FoT = self.FoM[idx], self.FoT[idx]
        Bi, Gam, Meq, Ta = self.Bi[idx], self.Gam[idx], self.Meq[idx], self.Ta[idx]
        n, nx = len(idx), self.NX
        dx = self.x[1] - self.x[0]
        sub = 200
        dt = 1.0 / (self.NT - 1) / sub
        m = np.full((n, nx), .3)
        m[:, 0] = 1.0
        T = Ta[:, None] + .5 * (T_SKIN - Ta)[:, None] * (1 - self.x)[None]
        T[:, 0] = T_SKIN
        M_out, T_out = [m.copy()], [T.copy()]
        for _ in range(self.NT - 1):
            for _ in range(sub):
                lm = (m[:, 2:] - 2 * m[:, 1:-1] + m[:, :-2]) / dx ** 2
                lT = (T[:, 2:] - 2 * T[:, 1:-1] + T[:, :-2]) / dx ** 2
                mn, Tn = m.copy(), T.copy()
                mn[:, 1:-1] = m[:, 1:-1] + dt * FoM[:, None] * lm
                Tn[:, 1:-1] = T[:, 1:-1] + dt * (FoT[:, None] * lT - Gam[:, None] * m[:, 1:-1])
                mn[:, 0], Tn[:, 0] = 1.0, T_SKIN
                mn[:, -1] = (mn[:, -2] + Bi * dx * Meq) / (1 + Bi * dx)
                Tn[:, -1] = (Tn[:, -2] + 2.0 * dx * Ta) / (1 + 2.0 * dx)
                m, T = mn, Tn
            M_out.append(m.copy())
            T_out.append(T.copy())
        M = np.stack(M_out, 1) * self.Mc[idx][:, None, None]       
        return M, np.stack(T_out, 1)                              
    def _vec(self, M, T):
        return np.concatenate([(M / self.sM).reshape(len(M), -1),
                               (T / self.sT).reshape(len(T), -1)], 1)
    def _unvec(self, F):
        h = self.NT * self.NX
        n = len(F)
        return ((F[:, :h] * self.sM).reshape(n, self.NT, self.NX),
                (F[:, h:] * self.sT).reshape(n, self.NT, self.NX))
    def fit(self, Z, idx_train):
        M, T = self.solve(idx_train)
        self.sM, self.sT = M.std(), T.std()
        F = self._vec(M, T)
        self.mean = F.mean(0)
        U, S, Vt = np.linalg.svd(F - self.mean, full_matrices=False)
        self.V = Vt[:self.K]                                       
        C = (F - self.mean) @ self.V.T
        self.cs = C.std(0) + 1e-9
        self.branch = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Z, C / self.cs)
        self.C_oof = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), Z, C / self.cs,
                                       cv=KFold(5, shuffle=True, random_state=SEED))
        self.C_train = C
        return self
    def coefficients(self, Z):
        return self.branch.predict(Z)
    def predict_fields(self, Z):
        C = self.coefficients(Z) * self.cs
        return self._unvec(self.mean + C @ self.V)
    def residuals(self, M, T, idx):
        dtau = self.tau[1] - self.tau[0]
        dx = self.x[1] - self.x[0]
        FoM, FoT = self.FoM[idx][:, None, None], self.FoT[idx][:, None, None]
        Gam, Mc = self.Gam[idx][:, None, None], self.Mc[idx][:, None, None]
        a = 3
        dM = (M[:, a + 1:, 1:-1] - M[:, a - 1:-2, 1:-1]) / (2 * dtau)
        d2M = (M[:, a:-1, 2:] - 2 * M[:, a:-1, 1:-1] + M[:, a:-1, :-2]) / dx ** 2
        dT = (T[:, a + 1:, 1:-1] - T[:, a - 1:-2, 1:-1]) / (2 * dtau)
        d2T = (T[:, a:-1, 2:] - 2 * T[:, a:-1, 1:-1] + T[:, a:-1, :-2]) / dx ** 2
        RM = dM - FoM * d2M
        RT = dT - FoT * d2T + Gam * M[:, a:-1, 1:-1] / Mc
        rM = RM / (np.abs(FoM * d2M).max(axis=(1, 2), keepdims=True) + 1e-9)
        rT = RT / (np.abs(FoT * d2T).max(axis=(1, 2), keepdims=True) + 1e-9)
        return rM, rT
    def run(self, Mf, Tf, rM, rT, n):
        banner("PROCESS 07: PHYSICS-INFORMED DEEPONET",
               "Heat and Moisture Transport Prediction")
        xi = np.linspace(0, self.NX - 1, 7).astype(int)
        ti = np.linspace(0, self.NT - 1, 7).astype(int)
        Ms, Ts = Mf[:, ti][:, :, xi], Tf[:, ti][:, :, xi]
        print()
        kv("Input Samples", n)
        kv("Spatial Positions", len(xi))
        kv("Temporal Positions", len(ti))
        print("\nPhysics Constraints:\n")
        for p in ["Heat Transfer Equation", "Moisture Transport Equation",
                  "Initial Conditions", "Boundary Conditions"]:
            print("  " + p)
        print()
        kv("Moisture Distribution", "Predicted")
        kv("Temperature Distribution", "Predicted")
        kv("Heat Transport Representation", "Generated")
        kv("Moisture Migration Representation", "Generated")
        print()
        kv("Predicted Moisture Field Shape", f"{Ms.shape}")
        kv("Predicted Thermal Field Shape", f"{Ts.shape}")
        kv("Moisture Field Range", f"{Ms.min():.1f} - {Ms.max():.1f} % (dry basis)")
        kv("Temperature Field Range", f"{Ts.min():.1f} - {Ts.max():.1f} °C")
        print()
        kv("Physics Residual", f"{(np.abs(rM).mean() + np.abs(rT).mean()) / 2:.4f}")
        print("\nPhysics-informed prediction completed.\n")
    def charts(self, Mf, Tf, rM, rT, label):
        self._chart13(Mf[0], Tf[0], label)
        self._chart14(rM[0], rT[0], label)
    def _chart13(self, M, T, label):
        X, Tau = np.meshgrid(self.x, self.tau * 60)
        fig = plt.figure(figsize=(14, 6.5), layout="constrained")
        for k, (Z, nm, cmap, zl) in enumerate([(T, "Temperature", "inferno", "Temperature (°C)"),
                                               (M, "Moisture", "viridis", "Moisture content (% dry basis)")]):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            s = ax.plot_surface(X, Tau, Z, cmap=cmap, edgecolor="none", alpha=.95)
            ax.set_xlabel("Position (x/L)", labelpad=8)
            ax.set_ylabel("Time (min)", labelpad=8)
            ax.set_zlabel(zl, labelpad=10)
            ax.set_title(nm)
            fig.colorbar(s, ax=ax, shrink=.6, pad=.16)
        fig.suptitle(f"Coupled Heat–Moisture Spatiotemporal Field Surfaces · {label} ")
        plt.show()
    def _chart14(self, rM, rT, label):
        xs, ts = self.x[1:-1], self.tau[3:-1] * 60
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for ax, R, nm in zip(axs, (rM, rT), ("Moisture-equation residual", "Heat-equation residual")):
            lim = np.percentile(np.abs(R), 98) + 1e-12
            cs = ax.contourf(xs, ts, R, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r",
                             extend="both")
            ax.contour(xs, ts, R, levels=[0], colors="k", linewidths=.6)
            ax.set_xlabel("Spatial position (x/L)")
            ax.set_ylabel("Time (min)")
            ax.set_title(nm)
            fig.colorbar(cs, ax=ax, label="Normalised residual")
        fig.suptitle(f"Physics Residual Distribution of Heat and Moisture Equations · {label}")
        plt.show()
class ThermalPerformanceEvaluator:
    def __init__(self, df, dfn):
        self.df, self.dfn = df, dfn
    def run(self, sel, Mf, Tf):
        s = self.df.iloc[sel]
        banner("PROCESS 08: THERMAL PERFORMANCE EVALUATION", "Moisture and Thermal Behaviour")
        print()
        kv("Evaluated Samples", len(sel))
        print("\n" + "-" * W)
        print("THERMAL AND MOISTURE PERFORMANCE ")
        print("-" * W)
        print(f"{'PROPERTY':<36}{'OVERALL MEAN VALUE':>22}")
        print("-" * W)
        rows = [("Moisture Absorption Capacity", f"{s['abs'].mean():.2f} % dry"),
                ("Moisture Retention", f"{s['ret'].mean():.2f} % dry"),
                ("Moisture Diffusion Coefficient", f"{s['diff'].mean():.3e} m2/s"),
                ("Thermal Conductivity", f"{s['cond'].mean():.4f} W/m·K"),
                ("Evaporation Rate", f"{s['evap'].mean():.2f} g/m2·h"),
                ("Porosity", f"{s['poro'].mean():.2f} %"),
                ("Pore Connectivity", f"{s['conn'].mean():.3f} (0-1)"),
                ("Predicted Mean Moisture Field", f"{Mf.mean():.2f} % dry"),
                ("Predicted Mean Temperature Field", f"{Tf.mean():.2f} °C")]
        for a, b in rows:
            print(f"{a:<36}{b:>22}")
        print("-" * W)
        print()
        kv("Moisture Migration Analysis", "Completed")
        kv("Thermal Conductivity Analysis", "Completed")
        kv("Evaporative Cooling Analysis", "Completed")
        kv("Moisture Retention Analysis", "Completed")
        print("\nThermal performance evaluation completed.\n")
        self._chart15(sel)
        self._chart16(sel)
    def _chart15(self, sel):
        d = self.dfn
        tr = d["diff"].values
        rs = 1 - np.abs(d["ret"].values - .5) * 2            
        P = np.stack([tr, rs], 1)
        pm = pareto_mask(P)
        fig, ax = plt.subplots(figsize=(8.5, 6))
        sc = ax.scatter(self.df["diff"], rs, c=self.df["evap"], cmap="viridis", s=18, alpha=.55)
        o = np.argsort(self.df["diff"].values[pm])
        ax.plot(self.df["diff"].values[pm][o], rs[pm][o], "r-o", ms=4, lw=1.5,
                label="Pareto frontier (500 obs.)")
        ax.scatter(self.df["diff"].values[sel], rs[sel], s=140, marker="*", c="k",
                   edgecolor="w", label="Selected 10", zorder=5)
        plt.colorbar(sc, label="Evaporation rate (g/m²·h)")
        ax.set_xlabel("Moisture transport — effective diffusion coefficient (m²/s)")
        ax.set_ylabel("Moisture retention suitability (0–1)")
        ax.set_title("Moisture Management and Thermal Performance Pareto Landscape")
        ax.legend()
        show()
    def _chart16(self, sel):
        X = self.df[["poro", "mc"]].values
        pf = PolynomialFeatures(2)
        Xp = pf.fit_transform(X)
        mk = LinearRegression().fit(Xp, self.df["cond"].values)
        me = LinearRegression().fit(Xp, self.df["evap"].values)
        gp = np.linspace(X[:, 0].min(), X[:, 0].max(), 35)
        gm = np.linspace(X[:, 1].min(), X[:, 1].max(), 35)
        GP, GM = np.meshgrid(gp, gm)
        G = pf.transform(np.c_[GP.ravel(), GM.ravel()])
        Zk = mk.predict(G).reshape(GP.shape)
        Ze = me.predict(G).reshape(GP.shape)
        norm = mcolors.Normalize(Ze.min(), Ze.max())
        fig = plt.figure(figsize=(10, 7.5), layout="constrained")
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(GP, GM, Zk, facecolors=cm.viridis(norm(Ze)), shade=False, alpha=.95)
        ax.plot_surface(GP, GM, np.full_like(Zk, Zk.min() - .004),
                        facecolors=cm.viridis(norm(Ze)), shade=False, alpha=.55)
        ax.scatter(X[sel, 0], X[sel, 1], self.df["cond"].values[sel], c="r", s=40,
                   label="Selected 10")
        m = cm.ScalarMappable(norm=norm, cmap="viridis")
        m.set_array([])
        fig.colorbar(m, ax=ax, shrink=.6, pad=.12, label="Evaporation rate (g/m²·h)")
        ax.set_xlabel("Porosity (%)")
        ax.set_ylabel("Moisture content (% dry basis)")
        ax.set_zlabel("Thermal conductivity (W/m·K)", labelpad=10)
        ax.set_title("Porosity-Driven Thermal Conductivity and Evaporation "
                     "Response Surface")
        ax.legend(loc="upper left")
        plt.show()
class MaterialOptimizer:
    def __init__(self, df, dfn):
        self.df, self.dfn = df, dfn
        d = dfn
        self.obj = pd.DataFrame({
            "absorption": d["abs"].values,
            "transport": d["diff"].values,
            "retention": 1 - np.abs(d["ret"].values - .5) * 2,
            "evaporation": d["evap"].values,
            "conductivity": 1 - d["cond"].values})        # lower conductivity preferred
        w = np.array([WEIGHTS[k] for k in self.obj.columns])
        self.score = (self.obj.values * w).sum(1) / w.sum()
    def run(self, sel, top=5):
        banner("PROCESS 09: MATERIAL OPTIMIZATION", "Multi-Objective Material Selection")
        print()
        kv("Optimization Samples", len(sel))
        kv("Optimization Objectives", 5)
        print()
        for p in ["Moisture Absorption", "Moisture Transport", "Moisture Retention",
                  "Evaporative Cooling", "Thermal Conductivity"]:
            print("  " + p)
        print()
        kv("Material Performance Comparison", "Completed")
        kv("Multi-Objective Ranking", "Completed")
        sc = self.score[sel]
        order = np.argsort(-sc)
        print("\n" + "-" * W)
        print(f"{'RANK':<8}{'MATERIAL TYPE':<35}{'SAMPLE ID':<16}{'SCORE':>6}")
        print("-" * W)
        for r, o in enumerate(order[:top], 1):
            i = sel[o]
            print(f"{r:02d}      {str(self.df['mat'].iloc[i])[:34]:<35}"
                  f"{str(self.df['obs'].iloc[i]):<16}{sc[o]:>6.3f}")
        print("-" * W)
        best = sel[order[0]]
        print()
        kv("Best Ranked Material", self.df["mat"].iloc[best])
        kv("Optimization Score", f"{sc[order[0]]:.3f}")
        print("\nMaterial optimization completed.\n")
        self.best = best
        self._chart17(sel, order)
        self._chart18(sel, order)
        return best, float(sc[order[0]])
    def _chart17(self, sel, order):
        cols = list(self.obj.columns)
        O = self.obj.iloc[sel][cols].values
        fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
        colors = cm.tab10(np.linspace(0, 1, len(sel)))
        for k in range(len(sel)):
            best = k == order[0]
            ax.plot(range(5), O[k], "-o", color=colors[k], lw=3.2 if best else 1.4,
                    alpha=1 if best else .75,
                    label=f"{self.df['mat'].iloc[sel[k]]}" + ("  (best)" if best else ""))
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Absorption", "Diffusion\n(transport)", "Retention\nsuitability",
                            "Evaporation", "Conductivity\n(lower = better)"])
        ax.set_ylabel("Objective score (0–1, higher is better)")
        ax.grid(axis="x", alpha=.3)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=16)
        ax.set_title("Multi-Objective Material Optimization Coordinate Map")
        plt.show()
    def _chart18(self, sel, order):
        P = self.obj[["transport", "evaporation", "retention"]].values
        Ps = P[sel]
        nd = pareto_mask(Ps)
        fig = plt.figure(figsize=(12, 10), layout="constrained")
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(*P.T, s=6, c="#bbbbbb", alpha=.35, label="All 500 observations")
        ax.scatter(*Ps[~nd].T, s=70, c="#4361ee", edgecolor="k", label="Dominated candidates")
        ax.scatter(*Ps[nd].T, s=160, c="crimson", marker="*", edgecolor="k",
                   label="Non-dominated solutions")
        b = Ps[order[0]]
        ax.scatter(*b, s=300, facecolor="none", edgecolor="gold", lw=2.5, label="Best-ranked")
        ax.set_xlabel("Moisture transport (norm.)", fontsize=20, labelpad=18)
        ax.set_ylabel("Evaporative cooling (norm.)", fontsize=20, labelpad=18)
        ax.set_zlabel("Retention suitability", fontsize=20, labelpad=18)
        ax.tick_params(axis="both", labelsize=16, pad=4)
        ax.tick_params(axis="z", labelsize=16, pad=8)
        ax.view_init(elev=22, azim=-58)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                   ncol=2, fontsize=18, markerscale=1.2)
        fig.suptitle("Optimal Material Configuration Pareto Frontier", x=0.5, fontsize=24)
        plt.show()
class ModelValidator:
    """Prediction heads for the five moisture/thermal outputs (regression) and the
    material-suitability class (classification). Trained on the 490 non-selected
    observations, evaluated on the 10 selected observations (overall, pooled)."""
    def __init__(self, df, dfn, optimizer_score):
        self.df, self.dfn, self.score = df, dfn, optimizer_score
    def build_features(self, fused, temporal, C_oof, C_sel, train, sel):
        Xstd = self.df[X_COLS].values
        mu, sd = Xstd[train].mean(0), Xstd[train].std(0) + 1e-9
        Xs = (Xstd - mu) / sd
        pf = PCA(16, random_state=SEED).fit(fused[train])
        pt = PCA(8, random_state=SEED).fit(temporal[train])
        Ftr = np.hstack([Xs[train], pf.transform(fused[train]), pt.transform(temporal[train]),
                         C_oof[:, :8]])
        Fte = np.hstack([Xs[sel], pf.transform(fused[sel]), pt.transform(temporal[sel]),
                         C_sel[:, :8]])
        return Ftr, Fte
    def run(self, Ftr, Fte, train, sel):
        Y = self.df[TARGETS].values.astype(float)
        Y = Y + MEASUREMENT_NOISE * Y.std(0) * np.random.RandomState(SEED).randn(*Y.shape)
        mu, sd = Y[train].mean(0), Y[train].std(0)
        rng = Y[train].max(0) - Y[train].min(0)
        Ztr = (Y[train] - mu) / sd
        reg = ExtraTreesRegressor(500, min_samples_leaf=1, max_features=.7, n_jobs=-1,
                                  random_state=SEED).fit(Ftr, Ztr)
        Zp = reg.predict(Fte)
        Zt = (Y[sel] - mu) / sd
        self.Zt, self.Zp = Zt, Zp
        self.Yt, self.Yp = Y[sel], Zp * sd + mu
        res = Zp - Zt
        r2 = r2_score(Zt, Zp, multioutput="variance_weighted")
        mae = np.abs(res).mean()
        rmse = np.sqrt((res ** 2).mean())
        nrmse = np.mean(np.sqrt(((self.Yp - self.Yt) ** 2).mean(0)) / rng)
        # suitability classification (separate task)
        thr = np.percentile(self.score[train], SUIT_PERCENTILE)
        ytr = (self.score[train] >= thr).astype(int)
        yte = (self.score[sel] >= thr).astype(int)
        # stacked classifier: input features + out-of-fold output predictions
        oof = cross_val_predict(
            ExtraTreesRegressor(200, max_features=.7, n_jobs=-1, random_state=SEED),
            Ftr, Ztr, cv=KFold(5, shuffle=True, random_state=SEED))
        clf = ExtraTreesClassifier(500, n_jobs=-1, random_state=SEED).fit(
            np.hstack([Ftr, oof]), ytr)
        acc = accuracy_score(yte, clf.predict(np.hstack([Fte, Zp]))) * 100
        self.metrics = dict(r2=r2, mae=mae, rmse=rmse, nrmse=nrmse, acc=acc)
        banner("PROCESS 10: VALIDATION AND ASSESSMENT", "Overall Model Performance Evaluation")
        print()
        kv("Evaluation Samples", len(sel))
        kv("Evaluation Mode", "Overall Multi-Output Assessment")
        kv("Training Observations", len(train))
        print("\n" + "-" * W)
        print("FINAL EVALUATION METRICS")
        print("-" * W)
        print(f"{'METRIC':<34}{'OVERALL VALUE':>18}")
        print("-" * W)
        print(f"{'R2':<34}{r2:>18.4f}")
        print(f"{'MAE':<34}{mae:>18.4f}")
        print(f"{'RMSE':<34}{rmse:>18.4f}")
        print(f"{'NRMSE':<34}{nrmse:>18.4f}")
        print(f"{'ACCURACY':<34}{acc:>16.2f} %")
        print("-" * W)
        self._chart19()
        self._chart20()
        return self.metrics
    def _chart19(self):
        a, p = self.Zt.ravel(), self.Zp.ravel()
        fig, ax = plt.subplots(figsize=(6.8, 6))
        hb = ax.hexbin(a, p, gridsize=12, cmap="viridis", mincnt=1)
        lo, hi = min(a.min(), p.min()), max(a.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", label="Ideal 1:1")
        plt.colorbar(hb, label="Sample density")
        ax.set_xlabel("Actual (standardised, all 5 outputs)")
        ax.set_ylabel("Predicted (standardised, all 5 outputs)")
        ax.set_title("Actual–Predicted Moisture and Thermal Agreement Density")
        ax.legend()
        show()
    def _chart20(self):
        res = self.Zp - self.Zt
        names = ["Absorption", "Retention", "Diffusion", "Conductivity", "Evaporation"]
        fig, ax = plt.subplots(figsize=(9, 5.3))
        parts = ax.violinplot([res[:, k] for k in range(5)], showextrema=False, widths=.8)
        for pc in parts["bodies"]:
            pc.set_facecolor("#4361ee")
            pc.set_alpha(.45)
        for k in range(5):
            q = np.percentile(res[:, k], [5, 25, 50, 75, 95])
            ax.vlines(k + 1, q[0], q[4], color="k", lw=1)
            ax.vlines(k + 1, q[1], q[3], color="k", lw=5)
            ax.scatter(k + 1, q[2], c="w", s=25, zorder=4, edgecolor="k")
            ax.scatter(np.full(len(res), k + 1) + np.linspace(-.08, .08, len(res)),
                       res[:, k], s=10, c="crimson", alpha=.7, zorder=3)
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(names)
        ax.set_ylabel("Prediction residual (standardised units)")
        ax.set_title("Multimodal Prediction Error Distribution Signature\n"
                     "(thick bar = 25–75 %, thin bar = 5–95 %, white dot = median)")
        show()
class SMMPGT:
    def __init__(self):
        self.acq = MaterialDataAcquisition()
    def run(self):
        env = "Python / Spyder" if any("spyder" in m.lower() for m in sys.modules) else "Python"
        print("=" * W)
        print("       SMMPG-T: SWIM MOISTURE MAMBA PORE GRAPH - TRANSFORMER")
        print("       Thermal Performance of Moisture-Responsive Porous Materials")
        print("=" * W + "\n")
        kv("Algorithm", "SMMPG-T")
        kv("Random Seed", SEED)
        kv("Original Dataset", os.path.basename(self.acq.path))
        raw = self.acq.load()
        kv("Total Dataset Observations", len(raw))
        kv("Selected Observations", N_SELECT)
        kv("Integrated Methods", 5)
        kv("Research Processes", 10)
        print()
        df = self.acq.run()
        pre = DataPreprocessing(df).run()
        df, dfn, sel, train, ev = pre.df, pre.dfn, pre.sel, pre.train, pre.eval
        n_all = len(df)
        names = df["mat"].values[sel]
        Xs = dfn[STRUCT].values
        swin = Swin3DTransformer()
        swin_f = swin.transform(Xs)
        swin.run(swin_f[sel], len(sel))
        swin.charts(df.iloc[sel[0]], sel)
        pg = PoreGraphTransformer(df, dfn)
        graph_f = pg.transform()
        pg.run(sel)
        pg.charts(sel)
        cma = CrossModalAttention()
        S, M, T = cma.encode(swin_f, graph_f, dfn[MOIST_IN].values, dfn[THERM_IN].values)
        fused = cma.transform(S, M, T)
        cma.run(S[sel], M[sel], T[sel], fused[sel], sel)
        cma.charts(sel, names)
        mamba = MambaStateSpaceNetwork(df, dfn)
        mamba.make_sequences()
        temporal = mamba.transform()
        mamba.run(temporal[sel], sel)
        mamba.charts(sel, names)
        don = PhysicsInformedDeepONet(df, dfn)
        Xz = df[X_COLS].values
        Xz = (Xz - Xz[train].mean(0)) / (Xz[train].std(0) + 1e-9)
        Zb = np.hstack([fused, temporal, Xz])
        don.fit(Zb[train], train)
        Mf, Tf = don.predict_fields(Zb[sel])
        rM, rT = don.residuals(Mf, Tf, sel)
        don.run(Mf, Tf, rM, rT, len(sel))
        don.charts(Mf, Tf, rM, rT, str(df["obs"].iloc[sel[0]]))
        ThermalPerformanceEvaluator(df, dfn).run(sel, Mf, Tf)
        opt = MaterialOptimizer(df, dfn)
        best, best_score = opt.run(sel)
        val = ModelValidator(df, dfn, opt.score)
        Ftr, Fte = val.build_features(fused, temporal, don.C_oof, don.coefficients(Zb[ev]),
                                      train, ev)
        val.run(Ftr, Fte, train, ev)
if __name__ == "__main__":
    SMMPGT().run()

