"""Smart Library | Data Mining & Borrowing Analytics (Streamlit)

Run:  streamlit run app.py
Data: data/time_based_borrowing_share.csv  (or upload a CSV in the sidebar)
Required columns: borrow_date, user_id, book_id, exam_period, hour_of_day
"""
import os
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Smart Library | Data Mining", page_icon="📚", layout="wide")

DATA_PATH = os.path.join("data", "time_based_borrowing_share.csv")
REQUIRED = ["borrow_date", "user_id", "book_id", "exam_period", "hour_of_day"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FEATURES = ["hour_of_day", "exam_period", "weekday_num", "month_num", "day_num", "week_num", "is_weekend"]
PALETTE = ["#a78bfa", "#34d399", "#f472b6", "#38bdf8", "#fbbf24", "#fb7185", "#818cf8", "#2dd4bf"]
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _v = (1, 0)
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

# ------------------------------------------------------------------ Theme
st.markdown("""
<style>
:root { --ink:#172033; --muted:#718096; --line:#e7ecf3; }
.stApp { background:linear-gradient(135deg,#f5f8ff 0%,#f7fbfc 45%,#f5f7fb 100%); color:var(--ink); }
.block-container { padding-top:1.3rem; padding-bottom:2rem; max-width:1500px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#111c35,#1d2e50); }
[data-testid="stSidebar"] * { color:#f2f6ff !important; }
[data-testid="stSidebar"] input { color:#172033 !important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background:rgba(255,255,255,.08); }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:16px 18px; border-radius:16px; box-shadow:0 5px 18px rgba(24,39,75,.05); }
[data-testid="stMetricLabel"] p { color:#718096 !important; }
[data-testid="stMetricValue"] { color:#172033 !important; }
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] { background:#fff; border:1px solid var(--line); padding:8px; border-radius:16px; }
.hero { padding:24px 28px; border-radius:20px; background:linear-gradient(110deg,#172642,#315b91); color:#fff; margin-bottom:18px; }
.hero h1 { color:#fff; margin:0; font-size:1.9rem; }
.hero p { color:#dbe8ff; margin:.4rem 0 0 0; }
.insight { background:#fff; border:1px solid var(--line); border-left:5px solid #315b91; border-radius:12px; padding:10px 16px; margin:6px 0; color:#25324b; }
@keyframes fadeUp { from {opacity:0; transform:translateY(16px);} to {opacity:1; transform:none;} }
@keyframes flow { 0% {background-position:0% 50%;} 100% {background-position:100% 50%;} }
.block-container > div { animation:fadeUp .55s ease both; }
.hero { background:linear-gradient(110deg,#172642,#315b91,#2a7f9e,#172642); background-size:300% 300%; animation:flow 10s ease infinite alternate; box-shadow:0 10px 30px rgba(23,38,66,.25); }
[data-testid="stMetric"], div[data-testid="stPlotlyChart"], .insight, .step { transition:transform .25s ease, box-shadow .25s ease; }
[data-testid="stMetric"]:hover, div[data-testid="stPlotlyChart"]:hover, .insight:hover, .step:hover { transform:translateY(-4px); box-shadow:0 14px 30px rgba(24,39,75,.15); }
.stTabs [data-baseweb="tab"] { border-radius:10px 10px 0 0; padding:8px 18px; transition:background .2s; }
.stTabs [data-baseweb="tab"]:hover { background:#e9f0fb; }
.stButton>button, .stDownloadButton>button { border-radius:10px; transition:transform .2s, box-shadow .2s; }
.stButton>button:hover, .stDownloadButton>button:hover { transform:translateY(-2px); box-shadow:0 6px 16px rgba(49,91,145,.3); }
.step { background:#fff; border:1px solid var(--line); border-radius:16px; padding:16px 20px; margin:10px 0; color:#25324b; }
.step b.n { display:inline-block; width:30px; height:30px; line-height:30px; text-align:center; border-radius:50%; background:#315b91; color:#fff; margin-right:10px; }
.badge { padding:3px 12px; border-radius:20px; background:#e9f0fb; color:#315b91; font-weight:600; }
</style>
<style>
:root { --line:rgba(167,139,250,.2); }
@keyframes grow { from { width:0; } }
.stApp { background:radial-gradient(1100px 600px at 85% -10%,#3b2a7a 0%,transparent 60%),radial-gradient(900px 500px at -10% 110%,#2a1d63 0%,transparent 55%),#0a0f1f; color:#e8ecf8; }
[data-testid="stHeader"] { background:transparent; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:#fff; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1226,#131b38); border-right:1px solid var(--line); }
[data-testid="stSidebar"] input { color:#e8ecf8 !important; }
[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"], .insight, .step, .card, .kpi {
  background:rgba(20,28,51,.78); border:1px solid var(--line); border-radius:16px; box-shadow:0 8px 24px rgba(0,0,0,.35); color:#dfe5f7; }
[data-testid="stMetricLabel"] p { color:#9aa6c4 !important; }
[data-testid="stMetricValue"] { color:#fff !important; }
.hero { background:linear-gradient(110deg,#1b1646,#4c3aa8,#7c5cf0,#1b1646); background-size:300% 300%; }
.insight { border-left:5px solid #a78bfa; }
.step b.n { background:#7c5cf0; }
.badge { background:rgba(167,139,250,.2); color:#c4b5fd; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:4px; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:9px 14px; border-radius:10px; width:100%; cursor:pointer; transition:background .2s, transform .2s; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(167,139,250,.16); transform:translateX(4px); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:linear-gradient(90deg,rgba(124,92,240,.6),rgba(124,92,240,.12)); border-left:3px solid #a78bfa; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
.kpi { padding:16px 18px; position:relative; }
.kpi .t { color:#9aa6c4; font-size:.8rem; }
.kpi .v { color:#fff; font-size:2rem; font-weight:700; line-height:1.25; }
.kpi .d { font-size:.78rem; }
.up { color:#34d399; } .down { color:#f87171; }
.kpi .ic { position:absolute; right:14px; top:14px; width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center; background:rgba(124,92,240,.28); }
.card { padding:16px 18px; margin-bottom:10px; }
.card h4 { margin:0 0 10px 0; font-size:.95rem; }
.row { display:flex; align-items:center; gap:10px; margin:10px 0; font-size:.82rem; color:#dfe5f7; }
.row .dot { width:10px; height:10px; border-radius:50%; }
.row .nm { width:92px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.row .bar { flex:1; height:7px; border-radius:6px; background:rgba(255,255,255,.09); overflow:hidden; }
.row .bar i { display:block; height:100%; border-radius:6px; background:linear-gradient(90deg,#7c5cf0,#c4b5fd); animation:grow 1.1s ease both; }
.row .ct { width:52px; text-align:right; color:#fff; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ Data layer
def demo_data(n=20000):
    """Synthetic data so the app can be demonstrated without a CSV."""
    rng = np.random.default_rng(42)
    days = pd.date_range("2024-09-01", "2025-06-30")
    w = np.array([(1.8 if d.month in (1, 5, 6) else 1.0) * (0.4 if d.dayofweek >= 5 else 1.0) for d in days])
    dates = pd.DatetimeIndex(rng.choice(days, size=n, p=w / w.sum()))
    return pd.DataFrame({
        "borrow_date": dates,
        "user_id": (rng.beta(1.2, 4, n) * 600).astype(int) + 1000,
        "book_id": (rng.beta(1.1, 5, n) * 1500).astype(int) + 1,
        "exam_period": dates.month.isin([1, 5, 6]).astype(int),
        "hour_of_day": np.clip(rng.normal(14, 4, n).round(), 8, 23).astype(int),
    })


def clean(raw):
    """Validate, type-cast and de-duplicate. Returns (clean_df, quality_report)."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    d = raw[REQUIRED].copy()
    n_raw = len(d)
    d["borrow_date"] = pd.to_datetime(d["borrow_date"], errors="coerce")
    for c in ["user_id", "book_id", "hour_of_day", "exam_period"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["borrow_date", "user_id", "book_id", "hour_of_day"])
    n_invalid = n_raw - len(d)
    d["exam_period"] = d["exam_period"].fillna(0).clip(0, 1).astype(int)
    d[["user_id", "book_id"]] = d[["user_id", "book_id"]].astype("int64")
    d["hour_of_day"] = d["hour_of_day"].astype(int).clip(0, 23)
    n_before = len(d)
    d = d.drop_duplicates()
    d["date"] = d["borrow_date"].dt.normalize()
    d["day_of_week"] = d["borrow_date"].dt.day_name()
    d["month"] = d["borrow_date"].dt.month
    d["year_month"] = d["borrow_date"].dt.to_period("M").astype(str)
    d["exam_label"] = d["exam_period"].map({0: "Non-exam", 1: "Exam period"})
    report = {"Raw rows": n_raw, "Invalid rows removed": n_invalid,
              "Duplicates removed": n_before - len(d), "Clean rows": len(d)}
    return d.reset_index(drop=True), report


@st.cache_data(show_spinner="Loading and cleaning data…")
def load_data(uploaded_file=None, use_demo=False):
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
    elif os.path.exists(DATA_PATH):
        raw = pd.read_csv(DATA_PATH)
    elif use_demo:
        raw = demo_data()
    else:
        return None, None
    return clean(raw)


# ------------------------------------------------------------------ UI helpers
def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def show(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=PALETTE, legend_title_text="", title_font_size=16)
    st.plotly_chart(fig, **STRETCH)


def show_df(d, height=None):
    st.dataframe(d, hide_index=True, height=height, **STRETCH)


def insight(text):
    st.markdown(f'<div class="insight">💡 {text}</div>', unsafe_allow_html=True)


def csv_button(label, d, name):
    st.download_button(label, d.to_csv(index=False).encode("utf-8"), name, "text/csv")


# ------------------------------------------------------------------ Sidebar
st.sidebar.markdown('<div style="font-size:1.35rem;font-weight:800;letter-spacing:.08em">📚 SMART LIBRARY</div>'
                    '<div style="font-size:.68rem;letter-spacing:.22em;opacity:.7">DATA MINING PROJECT</div>', unsafe_allow_html=True)
st.sidebar.caption("Data Mining & Borrowing Analytics")
uploaded = st.sidebar.file_uploader("Upload borrowing dataset (CSV)", type=["csv"])
demo = st.sidebar.toggle("Use demo data", value=False, help="Synthetic data, used only when no CSV is available.")
try:
    df, quality = load_data(uploaded, demo)
except ValueError as err:
    st.error(str(err))
    st.stop()

if df is None:
    hero("📚 Smart Library Analytics", "Borrowing insights • Demand forecasting • User segmentation")
    st.warning(f"No dataset found. Place a CSV at `{DATA_PATH}`, upload one in the sidebar, or switch on **Use demo data**.")
    st.stop()
if df.empty:
    st.error("The dataset has no valid rows after cleaning.")
    st.stop()

min_d, max_d = df["date"].min().date(), df["date"].max().date()
st.sidebar.markdown("### Filters")
rng_sel = st.sidebar.date_input("Borrowing date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
start, end = (pd.Timestamp(rng_sel[0]), pd.Timestamp(rng_sel[1])) if isinstance(rng_sel, (tuple, list)) and len(rng_sel) == 2 \
    else (pd.Timestamp(min_d), pd.Timestamp(max_d))
exam_sel = st.sidebar.multiselect("Exam period", ["Exam period", "Non-exam"], default=["Exam period", "Non-exam"])
hours = st.sidebar.slider("Hour range", 0, 23, (0, 23))


def apply_filters(d, s, e):
    return d[(d.date >= s) & (d.date <= e) & d.exam_label.isin(exam_sel) & d.hour_of_day.between(*hours)]


filtered = apply_filters(df, start, end).copy()
PAGES = ["Dashboard", "Book Search", "Borrowing Trends", "Books & Users", "Exam Analysis",
         "Demand Prediction", "Problem Detection", "User Clustering", "Project Workflow", "Dataset Explorer"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("User and book IDs are anonymized codes.")
if not (uploaded is not None or os.path.exists(DATA_PATH)):
    st.sidebar.info("Showing synthetic demo data.")

if filtered.empty and page not in ("Demand Prediction", "Dataset Explorer", "Book Search", "Problem Detection", "Project Workflow"):
    hero("📚 Smart Library Analytics", "No records match the current filters")
    st.info("Widen the date range, hour range or exam-period selection in the sidebar.")
    st.stop()


# ------------------------------------------------------------------ Pages
def page_overview(f):
    hero("📚 Smart Library Analytics", "Borrowing patterns • Popular books • Exam-time demand • Machine learning")
    st.caption(f"Period: {start.date()} → {end.date()}  |  Records: {len(f):,}")
    span = (end - start).days + 1
    prev = apply_filters(df, start - pd.Timedelta(days=span), start - pd.Timedelta(days=1))
    delta = f"{(len(f) / len(prev) - 1) * 100:+.1f}% vs previous period" if len(prev) else None
    c = st.columns(5)
    c[0].metric("Borrowing records", f"{len(f):,}", delta)
    c[1].metric("Unique users", f"{f.user_id.nunique():,}")
    c[2].metric("Unique book IDs", f"{f.book_id.nunique():,}")
    c[3].metric("Exam-period share", f"{f.exam_period.mean() * 100:.1f}%")
    c[4].metric("Peak hour", f"{int(f.hour_of_day.mode().iloc[0]):02d}:00")

    # Automatic insights
    wk = f.day_of_week.value_counts()
    top10 = f.book_id.value_counts().head(10).sum() / len(f) * 100
    per_user = len(f) / f.user_id.nunique()
    st.markdown("#### Key insights")
    insight(f"Busiest hour is **{int(f.hour_of_day.mode().iloc[0]):02d}:00** and busiest weekday is **{wk.idxmax()}** ({wk.max() / len(f) * 100:.1f}% of records).")
    insight(f"The top 10 book IDs account for **{top10:.1f}%** of all borrowing; the average user borrowed **{per_user:.1f}** times.")
    if f.exam_period.nunique() == 2:
        d = f.groupby(["date", "exam_label"]).size().groupby("exam_label").mean()
        insight(f"On active days, exam periods average **{d['Exam period']:.1f}** borrows/day vs **{d['Non-exam']:.1f}** otherwise "
                f"(**{(d['Exam period'] / d['Non-exam'] - 1) * 100:+.0f}%**).")

    a, b = st.columns(2)
    daily = f.groupby("date").size().reset_index(name="borrows")
    daily["7-day average"] = daily.borrows.rolling(7, min_periods=1).mean()
    with a:
        show(px.line(daily, x="date", y=["borrows", "7-day average"], title="Daily borrowing activity"))
    with b:
        hourly = f.groupby("hour_of_day").size().reindex(range(24), fill_value=0).reset_index(name="borrows")
        show(px.bar(hourly, x="hour_of_day", y="borrows", title="Borrowing by hour", labels={"hour_of_day": "Hour"}))
    a, b = st.columns(2)
    with a:
        top = f.book_id.value_counts().head(10).rename_axis("book_id").reset_index(name="borrows")
        top["book_id"] = "Book " + top.book_id.astype(str)
        show(px.bar(top.iloc[::-1], x="borrows", y="book_id", orientation="h", title="Top 10 borrowed books"))
    with b:
        week = f.day_of_week.value_counts().reindex(DAYS, fill_value=0).reset_index()
        week.columns = ["day", "borrows"]
        show(px.bar(week, x="day", y="borrows", title="Borrowing by weekday"))


def page_trends(f):
    hero("📈 Borrowing Trends", "Daily, monthly, weekday and hourly demand patterns")
    daily = f.groupby("date").size().reset_index(name="borrows")
    daily["30-day average"] = daily.borrows.rolling(30, min_periods=1).mean()
    show(px.area(daily, x="date", y="borrows", title="Daily borrowing volume").add_scatter(
        x=daily.date, y=daily["30-day average"], name="30-day average", line=dict(color="#e07a5f", width=2)), 380)
    a, b = st.columns(2)
    with a:
        month = f.groupby("year_month").size().reset_index(name="borrows")
        show(px.bar(month, x="year_month", y="borrows", title="Borrowing by month", labels={"year_month": "Month"}))
    with b:
        hourly = f.groupby("hour_of_day").size().reindex(range(24), fill_value=0).reset_index(name="borrows")
        show(px.line(hourly, x="hour_of_day", y="borrows", markers=True, title="Hourly demand"))
    heat = f.groupby(["day_of_week", "hour_of_day"]).size().unstack(fill_value=0).reindex(DAYS).fillna(0)
    show(px.imshow(heat, aspect="auto", color_continuous_scale="Purples", title="Weekday × hour demand heatmap",
                   labels=dict(x="Hour", y="", color="Records")), 420)


def page_books_users(f):
    hero("📖 Books & Users", "Popularity, user activity and co-borrowing recommendations")
    bc = f.book_id.value_counts()
    uc = f.user_id.value_counts()
    c = st.columns(4)
    c[0].metric("Top-10 books share", f"{bc.head(10).sum() / len(f) * 100:.1f}%")
    c[1].metric("Top-10% books share", f"{bc.head(max(1, len(bc) // 10)).sum() / len(f) * 100:.1f}%")
    c[2].metric("Repeat borrowers", f"{(uc >= 2).mean() * 100:.1f}%", help="Users with 2+ borrows")
    c[3].metric("Avg borrows / user", f"{uc.mean():.1f}")
    a, b = st.columns(2)
    with a:
        books = bc.head(20).rename_axis("book_id").reset_index(name="borrow_count")
        plot = books.assign(book_id="Book " + books.book_id.astype(str)).iloc[::-1]
        show(px.bar(plot, x="borrow_count", y="book_id", orientation="h", title="Top 20 books"), 480)
        show_df(books, 260)
    with b:
        users = uc.head(20).rename_axis("user_id").reset_index(name="borrow_count")
        plot = users.assign(user_id="User " + users.user_id.astype(str)).iloc[::-1]
        show(px.bar(plot, x="borrow_count", y="user_id", orientation="h", title="Top 20 most active users"), 480)
        show_df(users, 260)
    show(px.histogram(uc.rename("borrows"), x="borrows", nbins=40, title="Distribution of borrows per user"), 300)

    st.subheader("🔗 Book recommender (co-borrowing)")
    st.caption("Finds books borrowed by the same users. Score = cosine similarity of user sets.")
    book = st.selectbox("Choose a book ID", bc.head(200).index.tolist())
    readers = set(f.loc[f.book_id == book, "user_id"])
    others = f[f.user_id.isin(readers) & (f.book_id != book)]
    if others.empty:
        st.info("No co-borrowed books found for this selection.")
        return
    co = others.groupby("book_id").user_id.nunique()
    pop = f.groupby("book_id").user_id.nunique().reindex(co.index)
    rec = pd.DataFrame({"book_id": co.index, "shared_users": co.values,
                        "score": (co.values / np.sqrt(len(readers) * pop.values)).round(3)})
    show_df(rec.sort_values(["score", "shared_users"], ascending=False).head(10))


def page_exam(f):
    hero("📝 Exam Period Analysis", "How exam periods change borrowing volume and timing")
    daily = f.groupby(["date", "exam_label"]).size().reset_index(name="borrows")
    avg = daily.groupby("exam_label").borrows.mean()
    c = st.columns(3)
    c[0].metric("Exam records", f"{(f.exam_period == 1).sum():,}")
    c[1].metric("Non-exam records", f"{(f.exam_period == 0).sum():,}")
    if len(avg) == 2:
        c[2].metric("Avg borrows/day lift", f"{(avg['Exam period'] / avg['Non-exam'] - 1) * 100:+.1f}%")
        a = daily.loc[daily.exam_label == "Exam period", "borrows"]
        b = daily.loc[daily.exam_label == "Non-exam", "borrows"]
        if len(a) > 2 and len(b) > 2:
            p = mannwhitneyu(a, b).pvalue
            insight(f"Mann-Whitney U test on daily borrow counts: p = **{p:.4f}** → difference is "
                    f"**{'statistically significant' if p < 0.05 else 'not statistically significant'}** at the 5% level.")
    else:
        c[2].metric("Avg borrows/day", f"{daily.borrows.mean():.1f}")
        st.info("Select both Exam period and Non-exam in the sidebar to compare them.")
    a, b = st.columns(2)
    with a:
        show(px.box(daily, x="exam_label", y="borrows", color="exam_label", title="Daily borrows: exam vs non-exam"))
    with b:
        hc = f.groupby(["hour_of_day", "exam_label"]).size().reset_index(name="borrows")
        hc["share_pct"] = hc.borrows / hc.groupby("exam_label").borrows.transform("sum") * 100
        show(px.line(hc, x="hour_of_day", y="share_pct", color="exam_label", markers=True,
                     title="Hourly pattern (% of each group)", labels={"share_pct": "% of records"}))
    dc = f.groupby(["day_of_week", "exam_label"]).size().reset_index(name="borrows")
    dc["day_of_week"] = pd.Categorical(dc.day_of_week, categories=DAYS, ordered=True)
    show(px.bar(dc.sort_values("day_of_week"), x="day_of_week", y="borrows", color="exam_label",
                barmode="group", title="Weekday comparison"))


def add_calendar(g):
    g["weekday_num"] = g.date.dt.dayofweek
    g["month_num"] = g.date.dt.month
    g["day_num"] = g.date.dt.day
    g["week_num"] = g.date.dt.isocalendar().week.astype(int)
    g["is_weekend"] = (g.weekday_num >= 5).astype(int)
    return g


@st.cache_data(show_spinner=False)
def build_grid(d):
    """Complete date × hour grid (zeros included) so the model sees quiet hours too."""
    days = pd.date_range(d.date.min(), d.date.max())
    idx = pd.MultiIndex.from_product([days, range(24)], names=["date", "hour_of_day"])
    g = d.groupby(["date", "hour_of_day"]).size().reindex(idx, fill_value=0).rename("borrow_count").reset_index()
    exam = d.groupby("date").exam_period.max().reindex(days).ffill().fillna(0)
    g["exam_period"] = g.date.map(exam).astype(int)
    return add_calendar(g)


@st.cache_resource(show_spinner="Training models…")
def train_models(grid):
    split = int(len(grid) * 0.8)  # time-ordered split, no shuffling
    tr, te = grid.iloc[:split], grid.iloc[split:]
    base = tr.groupby(["weekday_num", "hour_of_day"]).borrow_count.mean().rename("p").reset_index()
    preds = {"Baseline (weekday-hour mean)": te.merge(base, on=["weekday_num", "hour_of_day"], how="left")
             .p.fillna(tr.borrow_count.mean()).to_numpy()}
    models = {"Random Forest": RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1),
              "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42)}
    for name, m in models.items():
        m.fit(tr[FEATURES], tr.borrow_count)
        preds[name] = np.maximum(m.predict(te[FEATURES]), 0)
    rows = [{"Model": n, "MAE": mean_absolute_error(te.borrow_count, p),
             "RMSE": float(np.sqrt(mean_squared_error(te.borrow_count, p))), "R²": r2_score(te.borrow_count, p)}
            for n, p in preds.items()]
    metrics = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = metrics[metrics.Model.isin(models)].iloc[0].Model
    final = models[best].fit(grid[FEATURES], grid.borrow_count)  # refit on all data for forecasting
    return metrics, te.assign(predicted=preds[best]), best, final


def page_prediction():
    hero("🤖 Demand Prediction", "Hourly borrowing demand model with a multi-day forecast")
    grid = build_grid(df)
    if len(grid) < 240:
        st.warning("At least 10 days of data are needed to train the prediction models.")
        return
    metrics, test, best, model = train_models(grid)
    st.caption("Models learn from calendar features only (hour, weekday, month, exam flag). "
               "Train/test split is time-ordered (first 80% train, last 20% test).")
    c = st.columns(4)
    row = metrics[metrics.Model == best].iloc[0]
    c[0].metric("Best model", best)
    c[1].metric("MAE (per hour)", f"{row.MAE:.2f}")
    c[2].metric("RMSE", f"{row.RMSE:.2f}")
    c[3].metric("R²", f"{row['R²']:.3f}")
    show_df(metrics.round(3))
    daily = test.groupby("date")[["borrow_count", "predicted"]].sum().reset_index().rename(columns={"borrow_count": "actual"})
    show(px.line(daily, x="date", y=["actual", "predicted"], title="Actual vs predicted daily demand (test period)"), 380)
    imp = pd.DataFrame({"feature": FEATURES, "importance": getattr(model, "feature_importances_", np.zeros(len(FEATURES)))})
    show(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h", title="Feature importance"), 320)

    st.subheader("Forecast")
    x1, x2, x3 = st.columns(3)
    horizon = x1.slider("Forecast horizon (days)", 7, 30, 14)
    exam = x2.selectbox("Assume exam period?", ["No", "Yes"], index=int(grid.exam_period.iloc[-1]))
    day = x3.date_input("Single-hour estimate: date", value=max_d + pd.Timedelta(days=1))
    fdays = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=horizon)
    fut = pd.MultiIndex.from_product([fdays, range(24)], names=["date", "hour_of_day"]).to_frame(index=False)
    fut["exam_period"] = 1 if exam == "Yes" else 0
    fut = add_calendar(fut)
    fut["predicted"] = np.maximum(model.predict(fut[FEATURES]), 0)
    hist = grid.groupby("date").borrow_count.sum().tail(60).reset_index().rename(columns={"borrow_count": "value"})
    hist["series"] = "History"
    fc = fut.groupby("date").predicted.sum().reset_index().rename(columns={"predicted": "value"})
    fc["series"] = "Forecast"
    show(px.line(pd.concat([hist, fc]), x="date", y="value", color="series", markers=True,
                 title=f"Next {horizon} days: forecast daily demand"), 380)
    csv_button("Download forecast CSV", fut[["date", "hour_of_day", "predicted"]].round(2), "demand_forecast.csv")
    hr = st.slider("Hour for single estimate", 0, 23, 12)
    d = pd.Timestamp(day)
    one = add_calendar(pd.DataFrame({"date": [d], "hour_of_day": [hr], "exam_period": [1 if exam == "Yes" else 0]}))
    st.success(f"Estimated borrowing records on {d.date()} at {hr:02d}:00: **{max(0.0, float(model.predict(one[FEATURES])[0])):.1f}**")
    st.caption("Educational estimate based on historical patterns, not a live library count.")


def page_clustering(f):
    hero("👥 User Clustering", "K-Means segmentation of borrowers by behaviour")
    u = f.groupby("user_id").agg(total_borrows=("book_id", "count"), unique_books=("book_id", "nunique"),
                                 active_days=("date", "nunique"), exam_share=("exam_period", "mean"),
                                 avg_hour=("hour_of_day", "mean")).reset_index()
    if len(u) < 10:
        st.info("At least 10 users are needed in the selected filters for clustering.")
        return
    feats = ["total_borrows", "unique_books", "active_days", "exam_share", "avg_hour"]
    X = StandardScaler().fit_transform(u[feats])
    kmax = min(8, len(u) - 1)
    sil = {k: silhouette_score(X, KMeans(k, random_state=42, n_init=10).fit_predict(X),
                               sample_size=min(len(X), 3000), random_state=42) for k in range(2, kmax + 1)}
    best_k = max(sil, key=sil.get)
    k = st.slider("Number of user groups", 2, kmax, best_k, help=f"Best silhouette score at k = {best_k}")
    u["cluster"] = KMeans(k, random_state=42, n_init=10).fit_predict(X)
    means = u.groupby("cluster")[feats].mean()
    z = (means - means.mean()) / means.std().replace(0, 1)
    names = {"total_borrows": "Heavy borrowers", "unique_books": "Explorers", "active_days": "Regulars",
             "exam_share": "Exam-focused", "avg_hour": "Late-hour users"}
    label = {c: f"C{c} · " + ("Casual users" if z.loc[c].max() < 0.3 else names[z.loc[c].idxmax()]) for c in means.index}
    u["segment"] = u.cluster.map(label)
    a, b = st.columns(2)
    with a:
        show(px.scatter(u, x="total_borrows", y="unique_books", color="segment", hover_data=["user_id"],
                        title="User segments"), 400)
    with b:
        show(px.line(x=list(sil), y=list(sil.values()), markers=True, title="Silhouette score by k",
                     labels={"x": "k", "y": "Silhouette"}), 400)
    prof = u.groupby("segment").agg(users=("user_id", "count"), **{c: (c, "mean") for c in feats}).round(2).reset_index()
    st.subheader("Segment profiles")
    show_df(prof)
    csv_button("Download user clusters CSV", u, "user_clusters.csv")


def page_explorer(f):
    hero("🗂️ Dataset Explorer", "Browse, search, export and audit the cleaned dataset")
    tab1, tab2 = st.tabs(["Data", "Data quality"])
    with tab1:
        q = st.text_input("Search user ID or book ID").strip()
        v = f
        if q:
            v = f[f.user_id.astype(str).str.contains(q, regex=False) | f.book_id.astype(str).str.contains(q, regex=False)]
        v = v.drop(columns=["date", "exam_label", "year_month"], errors="ignore")
        c = st.columns(3)
        c[0].metric("Filtered rows", f"{len(v):,}")
        c[1].metric("Missing cells", f"{int(v.isna().sum().sum()):,}")
        c[2].metric("Columns", v.shape[1])
        show_df(v.head(5000), 460)
        st.caption("Preview limited to 5,000 rows; the download contains all filtered rows.")
        csv_button("Download filtered CSV", v, "smart_library_filtered.csv")
    with tab2:
        c = st.columns(4)
        for col, (k, val) in zip(c, quality.items()):
            col.metric(k, f"{val:,}")
        st.markdown("**Column guide**")
        show_df(pd.DataFrame({"column": REQUIRED, "description": [
            "Borrowing date", "Anonymized user code", "Anonymized book code",
            "1 = exam period, 0 = non-exam", "Borrowing hour (0–23)"]}))
        show_df(df[["hour_of_day", "exam_period", "user_id", "book_id"]].describe().round(2).reset_index())


def kpi(title, value, delta, icon, good=True):
    return (f'<div class="kpi"><div class="ic">{icon}</div><div class="t">{title}</div>'
            f'<div class="v">{value}</div><div class="d {"up" if good else "down"}">{delta}</div></div>')


def bar_rows(items, rank=False):
    mx = max(v for _, v in items) or 1
    out = ""
    for i, (n, v) in enumerate(items):
        lead = (f'<span style="width:14px;opacity:.6">{i + 1}</span>'
                f'<span class="dot" style="background:{PALETTE[i % len(PALETTE)]}"></span>') if rank else ""
        out += (f'<div class="row">{lead}<span class="nm">{n}</span><span class="bar">'
                f'<i style="width:{v / mx * 100:.0f}%"></i></span><span class="ct">{v:,}</span></div>')
    return out


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def page_dashboard(f):
    t1, t2 = st.columns([3, 1.5])
    t1.markdown(f"<h2 style='margin:0'>Library Management Dashboard</h2>"
                f"<span style='color:#a78bfa'>Overview · {start.date()} → {end.date()}</span>", unsafe_allow_html=True)
    q = t2.text_input("Search", placeholder="🔎 Search book ID or user ID", label_visibility="collapsed").strip()
    if q:
        a, b = st.columns(2)
        for col, key, label in [(a, "book_id", "Matching books"), (b, "user_id", "Matching users")]:
            m = df[df[key].astype(str).str.contains(q, regex=False)][key].value_counts().head(5)
            with col:
                st.caption(label)
                show_df(m.rename_axis(key).reset_index(name="borrows")) if len(m) else st.caption("No match found")

    span = (end - start).days + 1
    prev = apply_filters(df, start - pd.Timedelta(days=span), start - pd.Timedelta(days=1))

    def dl(cur, old):
        if not old:
            return "—", True
        p = (cur / old - 1) * 100
        return f"{'↑' if p >= 0 else '↓'} {abs(p):.0f}% vs previous period", p >= 0

    hourly = f.groupby("hour_of_day").size().reindex(range(24), fill_value=0)
    peak = int(hourly.idxmax())
    d1, g1 = dl(len(f), len(prev))
    d2, g2 = dl(f.user_id.nunique(), prev.user_id.nunique())
    k = st.columns(4)
    k[0].markdown(kpi("Total checkouts", f"{len(f):,}", d1, "🛒", g1), unsafe_allow_html=True)
    k[1].markdown(kpi("Active borrowers", f"{f.user_id.nunique():,}", d2, "👥", g2), unsafe_allow_html=True)
    k[2].markdown(kpi("Exam-period share", f"{f.exam_period.mean() * 100:.1f}%", "of all checkouts", "📝"), unsafe_allow_html=True)
    k[3].markdown(kpi("Peak hour", f"{peak:02d}:00", f"{int(hourly.max()):,} checkouts at peak", "⏰"), unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.1, 1.5, 1.05])
    with c1:
        top = f.book_id.value_counts().head(10)
        card("Most popular books · Top 10", bar_rows([(f"Book {i}", int(v)) for i, v in top.items()], rank=True))
    with c2:
        hi, mid = hourly.quantile(0.8), hourly.quantile(0.4)
        cols = ["#c4b5fd" if h == peak else "#7c5cf0" if v >= hi else "#3b82c4" if v >= mid else "#3b3f7a" for h, v in hourly.items()]
        fig = px.bar(x=hourly.index, y=hourly.values, title="Peak traffic hours", labels={"x": "Hour", "y": "Checkouts"})
        fig.update_traces(marker_color=cols)
        show(fig, 290)
        week = f.day_of_week.value_counts().reindex(DAYS, fill_value=0)
        show(px.line(x=[d[:3] for d in DAYS], y=week.values, markers=True, title="Checkout trend by weekday",
                     labels={"x": "", "y": "Checkouts"}), 290)
    with c3:
        ex = f.exam_label.value_counts()
        fig = px.pie(names=ex.index, values=ex.values, hole=0.68, title="Exam vs non-exam")
        fig.add_annotation(text=f"TOTAL<br><b>{len(f):,}</b>", showarrow=False, font=dict(size=15))
        show(fig, 290)
        slot = np.select([f.hour_of_day.between(6, 11), f.hour_of_day.between(12, 16), f.hour_of_day.between(17, 20)],
                         ["Morning", "Afternoon", "Evening"], "Night")
        tod = pd.Series(slot).value_counts()
        card("Borrowing by time of day", bar_rows([(n, int(v)) for n, v in tod.items()]))

    b1, b2 = st.columns([1.35, 1])
    with b1:
        foot = f'<div style="opacity:.7;font-size:.78rem;margin-top:6px">Total this period: {len(f):,} checkouts · Peak: {week.idxmax()}</div>'
        card("Checkouts by day of week", bar_rows([(d[:3].upper(), int(v)) for d, v in week.items()]) + foot)
    with b2:
        bc, uc = f.book_id.value_counts(), f.user_id.value_counts()
        rep, multi = (uc >= 2).mean() * 100, (bc >= 2).mean() * 100
        prog = lambda n, p: (f'<div class="row"><span class="nm" style="width:130px">{n}</span><span class="bar">'
                             f'<i style="width:{p:.0f}%"></i></span><span class="ct">{p:.0f}%</span></div>')
        card("Collection activity",
             f'<div style="text-align:center"><div style="font-size:2rem;font-weight:700;color:#fff">{bc.size:,}</div>'
             f'<div style="opacity:.7;font-size:.8rem">books borrowed in this period</div></div>'
             + prog("Repeat borrowers", rep) + prog("Books borrowed 2+ times", multi))


def similar_books(d, book, n=10):
    readers = set(d.loc[d.book_id == book, "user_id"])
    o = d[d.user_id.isin(readers) & (d.book_id != book)]
    if o.empty:
        return pd.DataFrame()
    co = o.groupby("book_id").user_id.nunique()
    pop = d.groupby("book_id").user_id.nunique().reindex(co.index)
    r = pd.DataFrame({"book_id": co.index, "shared_users": co.values,
                      "similarity": (co.values / np.sqrt(len(readers) * pop.values)).round(3)})
    return r.sort_values(["similarity", "shared_users"], ascending=False).head(n)


def page_book_search():
    hero("🔎 Book Search", "Type any book ID (full or partial) to see how popular it is, when it is borrowed and who reads it")
    stats = df.groupby("book_id").agg(borrows=("user_id", "size"), readers=("user_id", "nunique"),
                                      first_borrowed=("date", "min"), last_borrowed=("date", "max"),
                                      exam_pct=("exam_period", "mean")).reset_index()
    stats["exam_pct"] = (stats.exam_pct * 100).round(1)
    stats["rank"] = stats.borrows.rank(ascending=False, method="min").astype(int)
    p90, med = stats.borrows.quantile(0.9), stats.borrows.median()
    stats["status"] = np.where(stats.borrows >= p90, "🔥 High demand", np.where(stats.borrows >= med, "✅ Normal", "🧊 Low demand"))
    c1, c2, c3 = st.columns([2, 1, 1])
    q = c1.text_input("Search book ID", placeholder="e.g. 1042 or 10").strip()
    sort = c2.selectbox("Sort by", ["Most borrowed", "Least borrowed", "Book ID"])
    min_b = c3.number_input("Min borrows", 0, int(stats.borrows.max()), 0)
    res = stats[stats.book_id.astype(str).str.contains(q, regex=False)] if q else stats
    res = res[res.borrows >= min_b]
    res = res.sort_values({"Most borrowed": "borrows", "Least borrowed": "borrows", "Book ID": "book_id"}[sort],
                          ascending=sort != "Most borrowed")
    m = st.columns(3)
    m[0].metric("Matching books", f"{len(res):,}")
    m[1].metric("Total books", f"{len(stats):,}")
    m[2].metric("High-demand books", f"{(stats.status == '🔥 High demand').sum():,}")
    if res.empty:
        st.warning("No book matches your search. Try a shorter ID or lower the minimum borrows.")
        return
    shown = res.assign(first_borrowed=res.first_borrowed.dt.date, last_borrowed=res.last_borrowed.dt.date)
    show_df(shown.head(300), 300)
    csv_button("Download search results", shown, "book_search_results.csv")
    sel = st.selectbox("Open book profile", res.book_id.head(300).tolist())
    r, b = stats[stats.book_id == sel].iloc[0], df[df.book_id == sel]
    st.markdown(f"### Book {sel} &nbsp; <span class='badge'>{r.status}</span>", unsafe_allow_html=True)
    k = st.columns(4)
    k[0].metric("Times borrowed", f"{r.borrows:,}")
    k[1].metric("Popularity rank", f"#{r['rank']:,} of {len(stats):,}")
    k[2].metric("Unique readers", f"{r.readers:,}")
    k[3].metric("Peak hour", f"{int(b.hour_of_day.mode().iloc[0]):02d}:00")
    insight(f"First borrowed on **{r.first_borrowed.date()}**, last on **{r.last_borrowed.date()}**; "
            f"**{r.exam_pct:.1f}%** of its borrows happen in exam periods; busiest weekday is **{b.day_of_week.mode().iloc[0]}**.")
    a, bb, c = st.columns(3)
    with a:
        show(px.bar(b.groupby("year_month").size().reset_index(name="borrows"), x="year_month", y="borrows", title="Borrows by month"), 300)
    with bb:
        show(px.bar(b.groupby("hour_of_day").size().reindex(range(24), fill_value=0).reset_index(name="borrows"),
                    x="hour_of_day", y="borrows", title="Borrows by hour"), 300)
    with c:
        w = b.day_of_week.value_counts().reindex(DAYS, fill_value=0).reset_index()
        w.columns = ["day", "borrows"]
        show(px.bar(w, x="day", y="borrows", title="Borrows by weekday"), 300)
    st.markdown("**Readers also borrowed**")
    sim = similar_books(df, sel)
    show_df(sim) if len(sim) else st.info("No co-borrowed books for this title.")


def page_problems():
    hero("🚨 Problem Detection", "The trained model is used to find unexpected demand surges, congestion risk and over-demanded books")
    grid = build_grid(df)
    if len(grid) < 240:
        st.warning("At least 10 days of data are needed to train the model.")
        return
    _, test, best, model = train_models(grid)
    st.caption(f"Detection uses the best trained model: **{best}**. A surge = actual demand far above what the model expects.")
    sens = st.slider("Sensitivity (standard deviations from prediction)", 1.0, 4.0, 2.0, 0.5)
    t = test.assign(excess=test.borrow_count - test.predicted)
    d = t.groupby("date")[["borrow_count", "predicted"]].sum().reset_index()
    d["excess"] = d.borrow_count - d.predicted
    d["flag"] = np.where(d.excess > sens * d.excess.std(), "Surge", np.where(d.excess < -sens * d.excess.std(), "Drop", "Normal"))
    k = st.columns(3)
    k[0].metric("Days analysed", f"{len(d):,}")
    k[1].metric("Surge days", f"{(d.flag == 'Surge').sum():,}")
    k[2].metric("Unusual drops", f"{(d.flag == 'Drop').sum():,}")
    fig = px.line(d, x="date", y=["borrow_count", "predicted"], title="Actual vs expected demand with detected anomalies")
    for lab, col in [("Surge", "#d62728"), ("Drop", "#f2b134")]:
        s = d[d.flag == lab]
        fig.add_scatter(x=s.date, y=s.borrow_count, mode="markers", name=lab, marker=dict(size=11, color=col))
    show(fig, 400)
    hot = t[t.excess > sens * t.excess.std()].sort_values("excess", ascending=False).head(10)
    st.markdown("**Largest unexpected hourly surges**")
    show_df(hot.assign(date=hot.date.dt.date)[["date", "hour_of_day", "borrow_count", "predicted", "excess"]].round(1)) if len(hot) else st.info("No hourly surges at this sensitivity.")

    st.subheader("Congestion risk (next 14 days)")
    fdays = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=14)
    fut = pd.MultiIndex.from_product([fdays, range(24)], names=["date", "hour_of_day"]).to_frame(index=False)
    fut["exam_period"] = int(grid.exam_period.iloc[-1])
    fut = add_calendar(fut)
    fut["predicted"] = np.maximum(model.predict(fut[FEATURES]), 0)
    limit = grid.borrow_count.quantile(0.95)
    risk = fut[fut.predicted >= limit].sort_values("predicted", ascending=False).head(15)
    if len(risk):
        insight(f"**{len(risk)}** upcoming hours are forecast above the historical 95th percentile ({limit:.0f} borrows/hour). Plan extra staff or desks for these slots.")
        show_df(risk.assign(date=risk.date.dt.date)[["date", "hour_of_day", "predicted"]].round(1))
    else:
        st.success("No congestion risk detected in the forecast window.")

    st.subheader("Over-demanded books")
    bc = df.book_id.value_counts()
    z = ((bc - bc.mean()) / bc.std()).rename("z_score")
    over = pd.DataFrame({"borrows": bc, "z_score": z.round(2)})
    over = over[over.z_score > 3].rename_axis("book_id").reset_index()
    if len(over):
        insight(f"**{len(over)}** books are borrowed far more than typical (over 3 standard deviations). Consider buying extra copies.")
        show_df(over.head(20))
    else:
        st.success("No book is abnormally over-demanded.")


def page_workflow():
    hero("🧭 Project Workflow", "From topic to detection: the complete data mining pipeline")
    grid = build_grid(df)
    steps = [
        ("Topic", "<b>Smart Library: time-based borrowing pattern mining.</b> Goal: understand when and what students borrow, predict demand and detect problems such as surges and shortages."),
        ("Dataset", f"{quality['Raw rows']:,} borrowing records, {df.user_id.nunique():,} users, {df.book_id.nunique():,} book IDs, from {min_d} to {max_d}."),
        ("Preprocessing", f"Type conversion, invalid rows removed (<b>{quality['Invalid rows removed']:,}</b>), duplicates removed (<b>{quality['Duplicates removed']:,}</b>), calendar features created, complete date × hour grid built "
                          f"(<b>{len(grid):,}</b> rows), features scaled for clustering."),
        ("Model training", "Random Forest and Gradient Boosting regressors (hourly demand) compared with a baseline on a time-ordered 80/20 split; K-Means with silhouette tuning for user segments."),
        ("Detect &amp; analyze", "The best model's expected demand is compared with actual demand to flag surges, forecast congestion hours and find over-demanded books. See the <b>Problem Detection</b> page."),
    ]
    for i, (title, body) in enumerate(steps, 1):
        st.markdown(f'<div class="step"><b class="n">{i}</b><b>{title}</b><br>{body}</div>', unsafe_allow_html=True)
    if len(grid) >= 240:
        metrics, _, best, _ = train_models(grid)
        st.subheader("Model results")
        show_df(metrics.round(3))
        insight(f"Best model: **{best}**. Lower MAE/RMSE and higher R² mean better demand estimates than the simple baseline.")


# ------------------------------------------------------------------ Router
if page == "Dashboard":
    page_dashboard(filtered)
elif page == "Borrowing Trends":
    page_trends(filtered)
elif page == "Books & Users":
    page_books_users(filtered)
elif page == "Exam Analysis":
    page_exam(filtered)
elif page == "Demand Prediction":
    page_prediction()
elif page == "Book Search":
    page_book_search()
elif page == "Problem Detection":
    page_problems()
elif page == "Project Workflow":
    page_workflow()
elif page == "User Clustering":
    page_clustering(filtered)
else:
    page_explorer(filtered)
