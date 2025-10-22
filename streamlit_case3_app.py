"""
Case 3 Interactive Explorer - Streamlit Web App
================================================

This is a web-based version of the interactive parameter explorer.

To run locally:
    pip install streamlit
    streamlit run streamlit_case3_app.py

To deploy (FREE):
    1. Push to GitHub
    2. Go to streamlit.io/cloud
    3. Connect your GitHub repo
    4. Deploy! (takes 2 minutes)

Share link with anyone - no installation needed!

Author: Akash Deep (Texas Tech University)
Date: October 21, 2025
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys

# Add temStaPy to path
sys.path.insert(0, r'lib/temStaPy_v0.5')
from temStaPy.distNTS import dnts, pnts, qnts

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="Case 3 Interactive Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_data
def cgmy_to_nts(C, G, M, Y, mu=0, sigma=1):
    """Convert CGMY parameters to NTS parameters"""
    alpha = Y
    theta = C * (G**Y + M**Y) / Y
    beta_raw = (M**Y - G**Y) / (M**Y + G**Y)
    gamma_param = sigma
    beta = beta_raw * sigma
    return [alpha, theta, beta, gamma_param, mu]

@st.cache_data
def compute_variance_nts(C, G, M, Y, sigma):
    """Compute theoretical variance"""
    if Y >= 2:
        return np.inf
    jump_var = C * (G**(Y-2) + M**(Y-2)) / (2 - Y)
    total_var = sigma**2 + jump_var
    return total_var

def safe_clip(arr, epsilon=1e-6):
    """Clip array to avoid division by zero"""
    return np.clip(arr, epsilon, 1-epsilon)

# ============================================================================
# FIXED PARAMETERS
# ============================================================================

mu, C, G, M = 0.0, 0.6, 5.0, 5.0
Y_bench = 1.2
sigma_bench = 1.0

# ============================================================================
# SIDEBAR - PARAMETER CONTROLS
# ============================================================================

st.sidebar.title("📊 Parameter Controls")
st.sidebar.markdown("---")

st.sidebar.subheader("Tail Thickness (Y)")
Y_fear = st.sidebar.slider(
    "Y_fear (thick tails)",
    min_value=0.5,
    max_value=1.5,
    value=0.9,
    step=0.05,
    help="Lower Y = thicker tails"
)

Y_greed = st.sidebar.slider(
    "Y_greed (thin tails)",
    min_value=1.0,
    max_value=1.55,
    value=1.5,
    step=0.05,
    help="Higher Y = thinner tails (max 1.55 for variance matching)"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Variance Matching (σ)")

sigma_fear = st.sidebar.slider(
    "σ_fear",
    min_value=0.5,
    max_value=1.5,
    value=1.11,
    step=0.01,
    help="Adjust to match variance"
)

sigma_greed = st.sidebar.slider(
    "σ_greed",
    min_value=0.3,
    max_value=1.0,
    value=0.58,
    step=0.01,
    help="Adjust to match variance"
)

# ============================================================================
# COMPUTE EVERYTHING
# ============================================================================

# Convert to NTS parameters
nts_bench = cgmy_to_nts(C, G, M, Y_bench, mu, sigma_bench)
nts_fear = cgmy_to_nts(C, G, M, Y_fear, mu, sigma_fear)
nts_greed = cgmy_to_nts(C, G, M, Y_greed, mu, sigma_greed)

# Compute variances
var_bench = compute_variance_nts(C, G, M, Y_bench, sigma_bench)
var_fear = compute_variance_nts(C, G, M, Y_fear, sigma_fear)
var_greed = compute_variance_nts(C, G, M, Y_greed, sigma_greed)

var_fear_pct = 100 * (var_fear / var_bench - 1)
var_greed_pct = 100 * (var_greed / var_bench - 1)

# Grids
x_grid = np.linspace(-8, 8, 1000)
u_grid = np.linspace(1e-3, 1-1e-3, 2000)

# Compute PDFs
pdf_bench = dnts(x_grid, nts_bench)
pdf_fear = dnts(x_grid, nts_fear)
pdf_greed = dnts(x_grid, nts_greed)

# Compute CDFs
cdf_bench = pnts(x_grid, nts_bench)
cdf_fear = pnts(x_grid, nts_fear)
cdf_greed = pnts(x_grid, nts_greed)

# Compute PWFs
q_bench = qnts(u_grid, nts_bench)
w_fear = pnts(q_bench, nts_fear)
w_greed = pnts(q_bench, nts_greed)

# Compute greed-fear index
u_safe = safe_clip(u_grid)
w_fear_safe = safe_clip(w_fear)
w_greed_safe = safe_clip(w_greed)

g_fear = w_fear_safe / (1 - u_safe) - 1 / u_safe
g_greed = w_greed_safe / (1 - u_safe) - 1 / u_safe

# Separation metrics
pwf_sep = np.max(np.abs(w_fear - w_greed))
g_sep = np.max(np.abs(g_fear - g_greed))

# Variance status
if abs(var_fear_pct) < 5 and abs(var_greed_pct) < 5:
    var_status = "GOOD ✅"
    var_color = "green"
elif abs(var_fear_pct) < 10 and abs(var_greed_pct) < 10:
    var_status = "FAIR ⚠️"
    var_color = "orange"
else:
    var_status = "POOR ❌"
    var_color = "red"

# ============================================================================
# MAIN PAGE - TITLE AND STATUS
# ============================================================================

st.title("📊 Case 3 Interactive Explorer: Tail-Thickness Channel")
st.markdown(f"### Variance Matching Status: :{var_color}[{var_status}]")

# Status metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Max PWF Separation", f"{pwf_sep:.4f}", f"{100*pwf_sep:.2f}%")
with col2:
    st.metric("Max g(u) Separation", f"{g_sep:.2f}")
with col3:
    st.metric("Fearful Var Diff", f"{var_fear_pct:+.1f}%")
with col4:
    st.metric("Greedy Var Diff", f"{var_greed_pct:+.1f}%")

st.markdown("---")

# ============================================================================
# PLOTS - TOP ROW
# ============================================================================

row1_col1, row1_col2, row1_col3 = st.columns(3)

with row1_col1:
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.plot(x_grid, pdf_bench, 'k-', lw=2, label='Benchmark')
    ax1.plot(x_grid, pdf_fear, 'b-', lw=2.5, label=f'Fearful (Y={Y_fear:.2f})')
    ax1.plot(x_grid, pdf_greed, 'r-', lw=2.5, label=f'Greedy (Y={Y_greed:.2f})')
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.set_title('PDFs (log scale)', fontweight='bold')
    ax1.set_yscale('log')
    ax1.set_ylim(1e-4, 1)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

with row1_col2:
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.plot(x_grid, cdf_bench, 'k-', lw=2, label='Benchmark')
    ax2.plot(x_grid, cdf_fear, 'b-', lw=2.5, label='Fearful')
    ax2.plot(x_grid, cdf_greed, 'r-', lw=2.5, label='Greedy')
    ax2.set_xlabel('x')
    ax2.set_ylabel('F(x)')
    ax2.set_title('CDFs', fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

with row1_col3:
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    ax3.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='45° line')
    ax3.plot(u_grid, w_fear, 'b-', lw=2.5, label='Fearful')
    ax3.plot(u_grid, w_greed, 'r-', lw=2.5, label='Greedy')
    ax3.set_xlabel('u')
    ax3.set_ylabel('w(u)')
    ax3.set_title(f'PWFs (sep: {pwf_sep:.4f})', fontweight='bold')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_aspect('equal')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    st.pyplot(fig3)

# ============================================================================
# GREED-FEAR INDEX
# ============================================================================

st.markdown("### Greed-Fear Index g(u)")
fig4, ax4 = plt.subplots(figsize=(14, 4))
ax4.axhline(y=0, color='k', linestyle='--', lw=1, alpha=0.5)
ax4.plot(u_grid, g_fear, 'b-', lw=2.5, label='Fearful')
ax4.plot(u_grid, g_greed, 'r-', lw=2.5, label='Greedy')
ax4.set_xlabel('u')
ax4.set_ylabel('g(u) = w(u)/(1-u) - 1/u')
ax4.set_title(f'Greed-Fear Index (max separation: {g_sep:.4f})', fontweight='bold')
ax4.set_xlim(0, 1)
ax4.legend()
ax4.grid(True, alpha=0.3)
st.pyplot(fig4)

# ============================================================================
# INFORMATION PANELS
# ============================================================================

st.markdown("---")

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.markdown("### 📋 Current Parameters")
    st.markdown(f"""
    **Benchmark:**
    - Y = {Y_bench:.2f}
    - σ = {sigma_bench:.2f}
    - Var = {var_bench:.4f}

    **Fearful (thick tails):**
    - Y = {Y_fear:.2f}
    - σ = {sigma_fear:.2f}
    - Var = {var_fear:.4f} ({var_fear_pct:+.1f}%)

    **Greedy (thin tails):**
    - Y = {Y_greed:.2f}
    - σ = {sigma_greed:.2f}
    - Var = {var_greed:.4f} ({var_greed_pct:+.1f}%)

    **Common:** μ={mu}, C={C}, G={G}, M={M}
    """)

with info_col2:
    st.markdown("### 📐 Key Formulas")
    st.latex(r"w(u) = F_{post}(Q_{prior}(u))")
    st.latex(r"g(u) = \frac{w(u)}{1-u} - \frac{1}{u}")
    st.latex(r"\text{Var}(X) = \sigma^2 + \frac{C(G^{Y-2} + M^{Y-2})}{2-Y}")
    st.markdown("**NTS Parameters:**")
    st.latex(r"\alpha = Y")
    st.latex(r"\theta = \frac{C(G^Y + M^Y)}{Y}")
    st.latex(r"\beta = \sigma \frac{M^Y - G^Y}{M^Y + G^Y}")

with info_col3:
    st.markdown("### 💡 Usage Tips")
    st.markdown("""
    - **Goal:** Achieve GOOD variance matching (<5%)
    - Adjust σ sliders to compensate for Y changes
    - Y_greed > 1.55 is mathematically impossible to variance-match
    - Larger Y separation = stronger tail effects
    - Watch how all plots update together
    - Green status = ready for analysis
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
**Case 3 Interactive Explorer** | *Probability-Weighting Functions for Normal Tempered-Stable Laws*
Authors: Akash Deep, Bhathiya Divelgama, Alex Trindade, W. Brent Lindquist, S. T. Rachev, Frank Fabozzi
Texas Tech University | October 2025
""")
