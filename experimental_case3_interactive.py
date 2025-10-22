"""
Interactive Parameter Explorer for Case 3 (Tail-Thickness Channel)
===================================================================

This script creates an interactive plot where you can adjust Y (tail index)
and sigma values using sliders to see the effects on:
- PDFs (log scale)
- CDFs
- PWFs
- Greed-fear index g(u)
- Variance matching

Usage:
    python experimental_case3_interactive.py

Controls:
    - Use sliders to adjust Y_fear, Y_greed, sigma_fear, sigma_greed
    - See real-time updates to all plots
    - Variance % shown in title to monitor matching

Author: Akash Deep (Texas Tech University)
Date: October 21, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import sys
import os

# Add temStaPy to path
sys.path.insert(0, r'lib\temStaPy_v0.5')
from temStaPy.distNTS import dnts, pnts, qnts

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def cgmy_to_nts(C, G, M, Y, mu=0, sigma=1):
    """Convert CGMY parameters to NTS parameters"""
    alpha = Y
    theta = C * (G**Y + M**Y) / Y
    beta_raw = (M**Y - G**Y) / (M**Y + G**Y)
    gamma_param = sigma
    beta = beta_raw * sigma
    return [alpha, theta, beta, gamma_param, mu]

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

# Common parameters (never change)
mu, C, G, M = 0.0, 0.6, 5.0, 5.0

# Benchmark (never change)
Y_bench = 1.2
sigma_bench = 1.0

# Initial values for sliders
Y_fear_init = 0.9
Y_greed_init = 1.5
sigma_fear_init = 1.11
sigma_greed_init = 0.58

# ============================================================================
# SETUP PLOTS
# ============================================================================

# Create figure with improved layout
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(3, 4, hspace=0.4, wspace=0.4,
                      left=0.05, right=0.97, top=0.93, bottom=0.12)

# Top row: PDFs, CDFs, PWFs
ax_pdf = fig.add_subplot(gs[0, 0])
ax_cdf = fig.add_subplot(gs[0, 1])
ax_pwf = fig.add_subplot(gs[0, 2])
ax_formulas = fig.add_subplot(gs[0, 3])  # NEW: Formulas panel

# Middle row: Greed-fear index (compressed) + Parameter info
ax_g = fig.add_subplot(gs[1, 0:3])  # Spans 3 columns instead of all
ax_params = fig.add_subplot(gs[1, 3])  # NEW: Parameter summary

# Bottom row: Variance comparison + separation metrics
ax_var = fig.add_subplot(gs[2, 0])
ax_info = fig.add_subplot(gs[2, 1:])

# Grids
x_grid = np.linspace(-8, 8, 1000)
u_grid = np.linspace(1e-3, 1-1e-3, 2000)

# ============================================================================
# COMPUTE AND PLOT FUNCTION
# ============================================================================

def compute_and_plot(Y_fear, Y_greed, sigma_fear, sigma_greed):
    """Recompute everything and update all plots"""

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

    # Compute greed-fear index: g(u) = w(u)/(1-u) - 1/u
    u_safe = safe_clip(u_grid)
    w_fear_safe = safe_clip(w_fear)
    w_greed_safe = safe_clip(w_greed)

    g_fear = w_fear_safe / (1 - u_safe) - 1 / u_safe
    g_greed = w_greed_safe / (1 - u_safe) - 1 / u_safe

    # Compute max separations for info
    pwf_sep = np.max(np.abs(w_fear - w_greed))
    g_sep = np.max(np.abs(g_fear - g_greed))

    # ========================================================================
    # UPDATE PLOTS
    # ========================================================================

    # Clear all axes
    for ax in [ax_pdf, ax_cdf, ax_pwf, ax_formulas, ax_g, ax_params, ax_var, ax_info]:
        ax.clear()

    # --- PLOT 1: PDFs (log scale) ---
    ax_pdf.plot(x_grid, pdf_bench, 'k-', lw=2, label='Benchmark (Y=1.2)')
    ax_pdf.plot(x_grid, pdf_fear, 'b-', lw=2.5, label=f'Fearful (Y={Y_fear:.2f})')
    ax_pdf.plot(x_grid, pdf_greed, 'r-', lw=2.5, label=f'Greedy (Y={Y_greed:.2f})')
    ax_pdf.set_xlabel('x', fontsize=11)
    ax_pdf.set_ylabel('f(x)', fontsize=11)
    ax_pdf.set_title('PDFs (log scale)', fontsize=12, fontweight='bold')
    ax_pdf.set_yscale('log')
    ax_pdf.set_ylim(1e-4, 1)
    ax_pdf.legend(fontsize=9)
    ax_pdf.grid(True, alpha=0.3)

    # --- PLOT 2: CDFs ---
    ax_cdf.plot(x_grid, cdf_bench, 'k-', lw=2, label='Benchmark')
    ax_cdf.plot(x_grid, cdf_fear, 'b-', lw=2.5, label='Fearful')
    ax_cdf.plot(x_grid, cdf_greed, 'r-', lw=2.5, label='Greedy')
    ax_cdf.set_xlabel('x', fontsize=11)
    ax_cdf.set_ylabel('F(x)', fontsize=11)
    ax_cdf.set_title('CDFs', fontsize=12, fontweight='bold')
    ax_cdf.legend(fontsize=9)
    ax_cdf.grid(True, alpha=0.3)
    ax_cdf.set_ylim(0, 1)

    # --- PLOT 3: PWFs ---
    ax_pwf.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='45° line')
    ax_pwf.plot(u_grid, w_fear, 'b-', lw=2.5, label='Fearful')
    ax_pwf.plot(u_grid, w_greed, 'r-', lw=2.5, label='Greedy')
    ax_pwf.set_xlabel('u', fontsize=11)
    ax_pwf.set_ylabel('w(u)', fontsize=11)
    ax_pwf.set_title(f'PWFs (max sep: {pwf_sep:.4f})', fontsize=12, fontweight='bold')
    ax_pwf.legend(fontsize=9)
    ax_pwf.grid(True, alpha=0.3)
    ax_pwf.set_xlim(0, 1)
    ax_pwf.set_ylim(0, 1)
    ax_pwf.set_aspect('equal')

    # --- PLOT 4: Formulas Panel ---
    ax_formulas.axis('off')
    formulas_text = """FORMULAS:

PWF:
w(u) = F_post(Q_prior(u))

Greed-Fear Index:
g(u) = w(u)/(1-u) - 1/u

Variance:
Var(X) = sigma^2 +
  C(G^(Y-2) + M^(Y-2))/(2-Y)

NTS Parameters:
alpha = Y
theta = C(G^Y + M^Y)/Y
beta = sigma*(M^Y-G^Y)/(M^Y+G^Y)
gamma = sigma"""

    ax_formulas.text(0.05, 0.95, formulas_text, transform=ax_formulas.transAxes,
                     fontsize=8.5, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.2, pad=0.6))
    ax_formulas.set_title('Key Equations', fontsize=10, fontweight='bold', pad=8)

    # --- PLOT 5: Greed-Fear Index (compressed) ---
    ax_g.axhline(y=0, color='k', linestyle='--', lw=1, alpha=0.5)
    ax_g.plot(u_grid, g_fear, 'b-', lw=2.5, label='Fearful')
    ax_g.plot(u_grid, g_greed, 'r-', lw=2.5, label='Greedy')
    ax_g.set_xlabel('u', fontsize=11)
    ax_g.set_ylabel('g(u) = w(u)/(1-u) - 1/u', fontsize=11)
    ax_g.set_title(f'Greed-Fear Index (max sep: {g_sep:.4f})', fontsize=12, fontweight='bold')
    ax_g.legend(fontsize=10)
    ax_g.grid(True, alpha=0.3)
    ax_g.set_xlim(0, 1)

    # --- PLOT 6: Parameter Summary Panel ---
    ax_params.axis('off')

    params_text = f"""CURRENT PARAMETERS:

Benchmark:
  Y = {Y_bench:.2f}
  sigma = {sigma_bench:.2f}
  Var = {var_bench:.4f}

Fearful (thick tails):
  Y = {Y_fear:.2f}
  sigma = {sigma_fear:.2f}
  Var = {var_fear:.4f}
  Diff: {var_fear_pct:+.1f}%

Greedy (thin tails):
  Y = {Y_greed:.2f}
  sigma = {sigma_greed:.2f}
  Var = {var_greed:.4f}
  Diff: {var_greed_pct:+.1f}%

Common:
  mu = {mu}
  C = {C}
  G = {G}
  M = {M}"""

    ax_params.text(0.05, 0.95, params_text, transform=ax_params.transAxes,
                   fontsize=8.5, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.2, pad=0.6))
    ax_params.set_title('Parameters', fontsize=10, fontweight='bold', pad=8)

    # --- PLOT 7: Variance Comparison ---
    labels = ['Benchmark', 'Fearful', 'Greedy']
    variances = [var_bench, var_fear, var_greed]
    colors = ['black', 'blue', 'red']
    bars = ax_var.bar(labels, variances, color=colors, alpha=0.7, edgecolor='black')

    # Add percentage labels
    ax_var.text(1, var_fear, f'{var_fear_pct:+.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax_var.text(2, var_greed, f'{var_greed_pct:+.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax_var.axhline(y=var_bench, color='k', linestyle='--', lw=1, alpha=0.5)
    ax_var.set_ylabel('Variance', fontsize=11)
    ax_var.set_title('Variance Comparison', fontsize=12, fontweight='bold')
    ax_var.grid(True, alpha=0.3, axis='y')

    # Color code based on matching quality
    if abs(var_fear_pct) < 5 and abs(var_greed_pct) < 5:
        var_status = 'GOOD'
        var_color = 'green'
    elif abs(var_fear_pct) < 10 and abs(var_greed_pct) < 10:
        var_status = 'FAIR'
        var_color = 'orange'
    else:
        var_status = 'POOR'
        var_color = 'red'

    # --- PLOT 8: Separation Metrics & Tips ---
    ax_info.axis('off')

    info_text = f"""SEPARATION METRICS:

Max PWF Difference:     {pwf_sep:.6f}  ({100*pwf_sep:.2f}%)
Max g(u) Difference:    {g_sep:.4f}

VARIANCE MATCHING:      {var_status}

USAGE TIPS:
- Adjust sigma sliders to achieve GOOD variance matching (<5% difference)
- Y_greed > 1.55 cannot be variance-matched with benchmark Y=1.2
- Larger separation in Y values = stronger tail effects
- Watch how PDFs, PWFs, and g(u) respond to parameter changes
- Green title = good variance match, Red = poor match"""

    ax_info.text(0.02, 0.98, info_text, transform=ax_info.transAxes,
                 fontsize=9, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.2, pad=0.8))

    # Main title with variance status
    fig.suptitle(f'Case 3 Interactive Explorer - Variance Matching: {var_status}',
                 fontsize=14, fontweight='bold', color=var_color)

    plt.draw()

# ============================================================================
# SETUP SLIDERS
# ============================================================================

# Create slider axes (repositioned for better spacing)
slider_height = 0.018
slider_width = 0.32

# Left side - Y sliders
ax_y_fear = plt.axes([0.12, 0.07, slider_width, slider_height])
ax_y_greed = plt.axes([0.12, 0.04, slider_width, slider_height])

# Right side - sigma sliders
ax_sigma_fear = plt.axes([0.58, 0.07, slider_width, slider_height])
ax_sigma_greed = plt.axes([0.58, 0.04, slider_width, slider_height])

# Create sliders with proper labels
slider_y_fear = Slider(ax_y_fear, 'Y_fear (thick)', 0.5, 1.5, valinit=Y_fear_init,
                        valstep=0.05, color='blue')
slider_y_greed = Slider(ax_y_greed, 'Y_greed (thin)', 1.0, 1.55, valinit=Y_greed_init,
                         valstep=0.05, color='red')
slider_sigma_fear = Slider(ax_sigma_fear, 'sigma_fear', 0.5, 1.5, valinit=sigma_fear_init,
                            valstep=0.01, color='blue')
slider_sigma_greed = Slider(ax_sigma_greed, 'sigma_greed', 0.3, 1.0, valinit=sigma_greed_init,
                             valstep=0.01, color='red')

# Update function
def update(val):
    """Called when any slider changes"""
    Y_fear = slider_y_fear.val
    Y_greed = slider_y_greed.val
    sigma_fear = slider_sigma_fear.val
    sigma_greed = slider_sigma_greed.val

    compute_and_plot(Y_fear, Y_greed, sigma_fear, sigma_greed)

# Connect sliders
slider_y_fear.on_changed(update)
slider_y_greed.on_changed(update)
slider_sigma_fear.on_changed(update)
slider_sigma_greed.on_changed(update)

# ============================================================================
# INITIAL PLOT
# ============================================================================

compute_and_plot(Y_fear_init, Y_greed_init, sigma_fear_init, sigma_greed_init)

print("="*80)
print("INTERACTIVE CASE 3 EXPLORER")
print("="*80)
print("\nControls:")
print("  - Y_fear slider: Adjust tail thickness for fearful (thick tails)")
print("  - Y_greed slider: Adjust tail thickness for greedy (thin tails)")
print("  - sigma_fear slider: Adjust sigma to match variance")
print("  - sigma_greed slider: Adjust sigma to match variance")
print("\nGoal: Get variance matching to GOOD (<5% difference)")
print("\nNote: Y_greed > 1.55 cannot be variance-matched!")
print("="*80)

plt.show()
