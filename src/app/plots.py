import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def plot_model_fit(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_plot: np.ndarray,
    y_pred: np.ndarray,
    model_degree: int,
    y_pred_analytical: np.ndarray = None,
) -> plt.Figure:
    """
    Plots the training data (scatter) vs the model prediction (line/curve).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        X_train,
        y_train,
        color="royalblue",
        alpha=0.6,
        s=80,
        edgecolors="w",
        label="Training Data",
    )
    ax.scatter(
        X_test,
        y_test,
        color="limegreen",
        alpha=0.8,
        s=80,
        marker="^",
        edgecolors="w",
        label="Test Data",
    )

    if y_pred_analytical is not None:
        ax.plot(
            X_plot,
            y_pred_analytical,
            color="black",
            alpha=0.7,
            linewidth=2,
            linestyle="--",
            label="Analytical Solution",
            zorder=5,
        )

    ax.plot(
        X_plot,
        y_pred,
        color="crimson",
        linewidth=3,
        label=f"Model (Degree {model_degree})",
    )

    ax.set_xlabel("X")
    ax.set_ylabel("y")
    ally_y = np.concatenate([y_train, y_test])
    ax.set_ylim(np.min(ally_y) - 5, np.max(ally_y) + 5)
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return fig


def plot_loss_curve(history: list) -> None:
    """
    Plots the training loss over iterations
    """
    st.write("Training Loss History (MSE + Reg):")
    st.line_chart(history)


def plot_feature_weights(theta: np.ndarray) -> None:
    """
    Plots the learned weights (coefficients) as a bar chart.
    """
    st.write("Learned Weights (Theta):")

    if theta is None:
        st.warning("Model not trained yet.")
        return

    coef_df = pd.DataFrame(theta, columns=["Weight Value"])
    coef_df.index.name = "Polynomial Feature Index"

    st.bar_chart(coef_df)
