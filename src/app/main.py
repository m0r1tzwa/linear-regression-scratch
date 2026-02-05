import numpy as np
import streamlit as st

from data.data_generator import DataGenerator
from src.app.plots import plot_feature_weights, plot_loss_curve, plot_model_fit
from src.engine.features import FeatureTransformer

# --- 1. Import ---
from src.engine.loss import MSELoss
from src.engine.model import LinearRegression
from src.engine.optimizer import GradientDescent
from src.engine.solver import NormalEquation

# --- Page Config ---
st.set_page_config(page_title="Linear Regression From Scratch", layout="wide")
st.title("Linear Regression: From Scratch (Modular)")


# --- Functions ---
def refresh_data():
    if "n_samples_slider" in st.session_state:
        n = st.session_state["n_samples_slider"]
        noise = st.session_state["noise_slider"]
        deg = st.session_state["degree_slider"]
    else:
        n, noise, deg = 100, 1.0, 2

    gen = DataGenerator(
        degree=deg, x_range=(-3, 3), num_samples=n, noise=noise, random_seed=42
    )
    X, y, _ = gen.generate()

    indices = np.arange(n)
    rng = np.random.default_rng()
    rng.shuffle(indices)

    split_idx = int(n * 0.8)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    st.session_state["data"] = {
        "X_train": X[train_idx],
        "y_train": y[train_idx],
        "X_test": X[test_idx],
        "y_test": y[test_idx],
    }


# --- Sidebar: Configuration ---
st.sidebar.header("1. Data Generation")

st.sidebar.slider(
    "Number of Samples", 10, 500, 100, key="n_samples_slider", on_change=refresh_data
)
st.sidebar.slider(
    "Noise Level", 0.0, 5.0, 1.0, key="noise_slider", on_change=refresh_data
)
st.sidebar.slider(
    "True Polynomial Degree", 1, 5, 2, key="degree_slider", on_change=refresh_data
)

if st.sidebar.button("Neue Zufallsdaten"):
    refresh_data()

st.sidebar.markdown("---")
st.sidebar.header("2. Model Config")
strategy = st.sidebar.radio(
    "Optimization Strategy",
    [
        "Batch Gradient Descent",
        "Mini-Batch Gradient Descent",
        "Stochastic Gradient Descent",
    ],
)
batch_size = None
if strategy == "Mini-Batch Gradient Descent":
    batch_size = st.sidebar.slider("Batch Size", 2, 64, 32)
elif strategy == "Stochastic Gradient Descent":
    batch_size = 1
model_degree = st.sidebar.slider("Model Complexity (Degree)", 1, 15, 2)
lr = st.sidebar.number_input("Learning Rate", value=0.001, format="%.4f")
iterations = st.sidebar.slider("Iterations", 100, 5000, 1000)
lambda_reg = st.sidebar.slider("L2 Regularization (Lambda)", 0.0, 10.0, 0.0)

# --- A. Generate / Load Data ---
if "data" not in st.session_state:
    refresh_data()

data = st.session_state["data"]
X_train = data["X_train"]
y_train = data["y_train"]
X_test = data["X_test"]
y_test = data["y_test"]

# --- B. Feature Engineering ---
transformer = FeatureTransformer(degree=model_degree, include_bias=True)
transformer.fit(X_train)

X_train_poly = transformer.transform(X_train)
X_test_poly = transformer.transform(X_test)

# --- C. Training ---
loss_fn = MSELoss(lambda_reg=lambda_reg)
optimizer = GradientDescent(learning_rate=lr)
model = LinearRegression(loss_fn=loss_fn, optimizer=optimizer, n_iterations=iterations)
solver = NormalEquation(lambda_reg=lambda_reg)
model.fit(X_train_poly, y_train, batch_size=batch_size)

# --- D. Visualization ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Model Prediction")
    x_range = (-3, 3)
    X_plot = np.linspace(x_range[0], x_range[1], 200).reshape(-1, 1)
    X_plot_poly = transformer.transform(X_plot)

    total_history = len(model.theta_history)
    selected_step = st.slider(
        "Select Training Step",
        0,
        total_history - 1,
        total_history - 1,
        key="epoch_slider",
    )

    show_analytical = st.checkbox(
        "Show Analytical Solution (Normal Equation)", value=False
    )
    y_analytical_pred = None

    if show_analytical:
        theta_analytical = solver.solve(X_train_poly, y_train)
        y_analytical_pred = X_plot_poly.dot(theta_analytical)

    historical_theta = model.theta_history[selected_step]
    y_plot_pred = X_plot_poly.dot(historical_theta)

    fig = plot_model_fit(
        X_train,
        y_train,
        X_test,
        y_test,
        X_plot,
        y_plot_pred,
        model_degree,
        y_pred_analytical=y_analytical_pred,
    )
    st.pyplot(fig)

    st.markdown("## Learned Equation")
    terms = []
    coeffs = historical_theta.flatten()
    for i, w in enumerate(coeffs):
        if abs(w) > 0.001:
            sign = "+" if w >= 0 else "-"
            w_abs = abs(w)
            if i == 0:
                terms.append(f"{w:.2f}")
            else:
                terms.append(f"{sign} {w_abs:.2f} x^{{{i}}}")

    equation_str = " ".join(terms)
    if equation_str.startswith("+"):
        equation_str = equation_str[2:]

    st.latex(f"h_\\theta(x) = {equation_str}")

with col2:
    st.subheader("Metrics & Internals")

    y_train_pred_final = model.predict(X_train_poly)
    y_test_pred_final = model.predict(X_test_poly)

    mse_train = np.mean((y_train_pred_final - y_train) ** 2)
    mse_test = np.mean((y_test_pred_final - y_test) ** 2)
    delta = mse_test - mse_train

    st.metric("Train MSE", f"{mse_train:.4f}")
    st.metric(
        "Test MSE", f"{mse_test:.4f}", delta=f"{delta:.4f}", delta_color="inverse"
    )

    if mse_test > mse_train * 2.0:
        st.error("Strong Overfitting!")

    st.divider()

    plot_loss_curve(model.history)
    plot_feature_weights(historical_theta)
