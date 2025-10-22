# PWF Interactive Demo

Interactive exploration tools for **Probability Weighting Functions (PWFs)** derived from **Normal Tempered-Stable (NTS)** distributions.

## 🚀 Quick Start

### Run Streamlit Web App
```bash
pip install -r requirements.txt
streamlit run streamlit_case3_app.py
```

Opens in browser at `http://localhost:8501`

### Run Matplotlib Interactive Version
```bash
python experimental_case3_interactive.py
```

## 📊 What's Included

### 1. Streamlit Web App (`streamlit_case3_app.py`)
- **Best for sharing** - Works in any browser, no Python knowledge needed
- Sidebar parameter controls (Y and σ sliders)
- Real-time visualization updates
- Color-coded variance matching status (GREEN/ORANGE/RED)
- Professional web interface

**Perfect for:**
- Sharing with collaborators
- Remote exploration
- Deploying to Streamlit Cloud

### 2. Matplotlib Interactive Tool (`experimental_case3_interactive.py`)
- Desktop application with interactive sliders
- All 8 visualization panels
- Real-time parameter adjustments
- Detailed formulas and metrics

**Perfect for:**
- Local experimentation
- Quick parameter testing
- Offline work

## 🎯 Case 3: Tail-Thickness Channel

Explore how tail thickness (parameter Y) affects probability weighting:

- **Fearful investor**: Thicker tails (Y < 1.2)
- **Greedy investor**: Thinner tails (Y > 1.2)
- **Variance matching**: Adjust σ to isolate tail effects

## 🔧 Features

### Interactive Parameters
- **Y_fear**: Tail thickness for fearful case (0.5 to 1.5)
- **Y_greed**: Tail thickness for greedy case (1.0 to 1.55)
- **σ_fear**: Variance matching for fearful
- **σ_greed**: Variance matching for greedy

### Visualizations
1. **PDFs (log scale)** - Distribution shapes
2. **CDFs** - Cumulative distributions
3. **PWFs** - Probability weighting functions
4. **Greed-Fear Index g(u)** - Risk attitude measure
5. **Variance Analysis** - Matching status
6. **Information Metrics** - Separation measures

### Auto Status Indicators
- ✅ **GREEN**: Both variances within ±5% (GOOD)
- ⚠️ **ORANGE**: Both within ±10% (FAIR)
- ❌ **RED**: Larger than 10% mismatch (POOR)

## 📦 Dependencies

- Python 3.8+
- streamlit >= 1.50.0
- numpy >= 1.23
- matplotlib >= 3.5
- scipy >= 1.9
- temStaPy (included in `lib/`)

## 🌐 Deploy to Streamlit Cloud (FREE)

1. Push this repo to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Sign in with GitHub
4. Click "New app" → Select this repo
5. Main file: `streamlit_case3_app.py`
6. Click "Deploy!"

Share the public URL with anyone - no installation needed!

## 📚 Research Context

This demo accompanies the research paper:

**"Probability-Weighting Functions for Normal Tempered-Stable Laws"**

*Authors*: Akash Deep, Bhathiya Divelgama, Alex Trindade, W. Brent Lindquist, S. T. Rachev, Frank Fabozzi

*Affiliation*: Texas Tech University

### Key Concepts

**Probability Weighting Function (PWF):**
```
w(u) = F_posterior(Q_prior(u))
```

**Greed-Fear Index:**
```
g(u) = w(u)/(1-u) - 1/u
```

**NTS Variance Formula:**
```
Var(X) = σ² + C(G^(Y-2) + M^(Y-2))/(2-Y)
```

## 🎓 Usage Tips

1. **Goal**: Achieve GREEN variance matching (<5% difference)
2. Adjust σ sliders to compensate for Y changes
3. Y_greed > 1.55 is mathematically impossible to variance-match with Y_bench = 1.2
4. Larger Y separation = stronger tail effects
5. Watch how all plots update together in real-time

## 📧 Contact

**Akash Deep**
Texas Tech University
October 2025

---

*For full paper details, see the main research repository.*
