# Linear Regression from Scratch

A didactic, modular implementation of Linear Regression in pure Python & NumPy. The goal is to make the mathematics behind the algorithm transparent and testable without relying on high-level ML libraries.

## Features

* **Modular Engine:** Clean separation of `Model`, `Optimizer` (Gradient Descent), `Loss` (MSE + L2 Reg), and `Solver` (Normal Equation).
* **Interactive Dashboard:** Streamlit app to visualize convergence, decision boundaries, and hyperparameter effects in real-time.

## Installation & Usage

### 1. Setup
```bash
# Install dependencies
uv sync
```
### 2. Run the App
```bash
# Start the interactive dashboard in your browser
uv run streamlit run src/app/main.py
```
## Project Structure
* **src/engine**: Core mathematical logic.
* **src/app**: Visualization and UI (Streamlit).
