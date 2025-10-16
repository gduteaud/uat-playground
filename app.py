import math
import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# -----------------------------
# Utility types and structures
# -----------------------------
@dataclass
class NetworkParameters:
    weights_input_to_hidden: np.ndarray  # shape: (1, hidden_units)
    biases_hidden: np.ndarray            # shape: (hidden_units,)
    weights_hidden_to_output: np.ndarray # shape: (hidden_units, 1)
    bias_output: float                   # scalar


# -----------------------------
# Activations
# -----------------------------
def get_activation(name: str) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    def act(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def der(z: np.ndarray) -> np.ndarray:
        return (z > 0.0).astype(z.dtype)

    return act, der


# -----------------------------
# MLP forward and training
# -----------------------------
def initialize_parameters(hidden_units: int, rng: np.random.Generator) -> NetworkParameters:
    # He initialization for ReLU activations
    w1 = rng.normal(loc=0.0, scale=math.sqrt(2.0 / 1.0), size=(1, hidden_units))
    b1 = np.zeros((hidden_units,), dtype=np.float64)
    w2 = rng.normal(loc=0.0, scale=math.sqrt(2.0 / float(hidden_units)), size=(hidden_units, 1))
    b2 = 0.0
    return NetworkParameters(w1, b1, w2, b2)


def forward_pass(x_values: np.ndarray, params: NetworkParameters, activation_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    activation, _ = get_activation(activation_name)
    pre_activation_hidden = x_values @ params.weights_input_to_hidden + params.biases_hidden  # (N, H)
    hidden_activations = activation(pre_activation_hidden)  # (N, H)
    y_pred = hidden_activations @ params.weights_hidden_to_output + params.bias_output  # (N, 1)
    return hidden_activations, pre_activation_hidden, y_pred


def compute_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    errors = y_pred - y_true
    return float(np.mean(errors * errors))


def train_one_batch(
    x_values: np.ndarray,
    y_true: np.ndarray,
    params: NetworkParameters,
    activation_name: str,
    learning_rate: float,
) -> Tuple[NetworkParameters, float]:
    # Forward
    _, pre_activation_hidden, y_pred = forward_pass(x_values, params, activation_name)
    _, activation_derivative = get_activation(activation_name)

    # Loss and gradient at output
    num_examples = float(x_values.shape[0])
    residual = (y_pred - y_true)  # (N, 1)
    loss = float(np.mean(residual * residual))
    dL_dy_pred = (2.0 / num_examples) * residual  # (N, 1)

    # Backprop to hidden
    hidden_activations = None  # compute efficiently without redoing full forward
    # Recompute hidden activations here to keep interfaces simpler
    activation, _ = get_activation(activation_name)
    hidden_activations = activation(pre_activation_hidden)  # (N, H)

    # Gradients for second layer
    grad_weights_hidden_to_output = hidden_activations.T @ dL_dy_pred  # (H, 1)
    grad_bias_output = float(np.sum(dL_dy_pred))  # scalar

    # Backprop to first layer
    dL_dhidden = dL_dy_pred @ params.weights_hidden_to_output.T  # (N, H)
    d_hidden_d_pre_activation = activation_derivative(pre_activation_hidden)  # (N, H)
    dL_d_pre_activation = dL_dhidden * d_hidden_d_pre_activation  # (N, H)
    grad_weights_input_to_hidden = x_values.T @ dL_d_pre_activation  # (1, H)
    grad_biases_hidden = np.sum(dL_d_pre_activation, axis=0)  # (H,)

    # Gradient step
    params.weights_input_to_hidden -= learning_rate * grad_weights_input_to_hidden
    params.biases_hidden -= learning_rate * grad_biases_hidden
    params.weights_hidden_to_output -= learning_rate * grad_weights_hidden_to_output
    params.bias_output -= learning_rate * grad_bias_output

    return params, loss


def evaluate_custom_expression(expression: str, x: np.ndarray) -> np.ndarray:
    # Very limited, explicit namespace for safety
    allowed_names: Dict[str, object] = {
        name: getattr(np, name)
        for name in [
            "sin", "cos", "tan", "tanh", "exp", "log", "log10", "sqrt", "abs",
            "maximum", "minimum", "where", "sign", "clip", "arctan", "arcsin", "arccos",
            "sinh", "cosh", "arctanh", "arcsinh", "arccosh", "pi"
        ]
        if hasattr(np, name)
    }
    allowed_names.update({"np": np, "x": x})
    compiled = compile(expression, "<expr>", "eval")
    return np.asarray(eval(compiled, {"__builtins__": {}}, allowed_names), dtype=np.float64)


# -----------------------------
# Streamlit UI and orchestration
# -----------------------------
st.set_page_config(page_title="Universal Approximation Demo", layout="wide")
st.title("Universal Approximation Theorem — Visual Demo")
st.write(
    "Train a 1-hidden-layer neural network (NumPy) to approximate a target function."
)


def config_fingerprint(hidden_units: int, activation_name: str, seed: int) -> str:
    return hashlib.sha256(f"{hidden_units}|{activation_name}|{seed}".encode("utf-8")).hexdigest()


with st.sidebar:
    st.header("Data")
    function_choice = st.selectbox(
        "Target function",
        [
            "Sine",
            "Polynomial x",
            "Polynomial x^2",
            "Polynomial x^3 - x",
            "Polynomial x^5 - 10x^3 + 9x",
            "Polynomial (x-1)(x+1)(x-2)",
            "Custom expression",
        ],
        index=0,
    )

    custom_expression = "sin(2*x) + 0.3*cos(5*x)" if function_choice == "Custom expression" else ""
    custom_expression = st.text_input("Custom expression f(x)", value=custom_expression, help="NumPy syntax, variable is x", disabled=function_choice != "Custom expression")

    # Symmetric domain control: x in [-R, R]
    R = st.number_input("Range R (domain: [-R, R])", value=3.0, min_value=0.5, max_value=10.0, step=0.5)
    x_min = -float(R)
    x_max = float(R)
    num_points = int(st.number_input("Number of samples (max 512)", value=64, min_value=1, max_value=512, step=32))
    noise_std = st.number_input("Noise std (added to target)", value=0.0, min_value=0.0, max_value=0.5, step=0.01)

    st.header("Network")
    activation_name = "ReLU"  # enforced
    hidden_units = int(st.number_input("Hidden neurons (max 128)", value=32, min_value=1, max_value=128, step=1))
    learning_rate = st.number_input("Learning rate", value=0.05, min_value=0.0001, max_value=1.0, step=0.01, format="%f")
    epochs_per_click = int(st.number_input("Epochs per Train", value=200, min_value=10, max_value=5000, step=10))
    seed = 42  # fixed seed

    col_btn1, col_btn2, col_btn3 = st.columns(3)
    with col_btn1:
        reset_weights = st.button("Reset weights")
    with col_btn2:
        train_now = st.button("Train")
    with col_btn3:
        clear_history = st.button("Clear loss history")


# Prepare data
rng = np.random.default_rng(int(seed))
x_values = np.linspace(x_min, x_max, int(num_points), dtype=np.float64).reshape(-1, 1)
# Scale inputs to [-1, 1] based on symmetric range R
x_scaled = x_values / max(abs(x_max), 1e-12)

try:
    if function_choice == "Sine":
        y_noiseless = np.sin(x_values)
    elif function_choice == "Polynomial x":
        y_noiseless = x_values
    elif function_choice == "Polynomial x^2":
        y_noiseless = x_values ** 2
    elif function_choice == "Polynomial x^3 - x":
        y_noiseless = x_values ** 3 - x_values
    elif function_choice == "Polynomial x^5 - 10x^3 + 9x":
        y_noiseless = x_values ** 5 - 10 * (x_values ** 3) + 9 * x_values
    elif function_choice == "Polynomial (x-1)(x+1)(x-2)":
        y_noiseless = (x_values - 1.0) * (x_values + 1.0) * (x_values - 2.0)
    else:
        y_noiseless = evaluate_custom_expression(custom_expression, x_values)
except Exception as exc:
    st.error(f"Error in custom expression: {exc}")
    y_noiseless = np.zeros_like(x_values)

if noise_std > 0.0:
    y_true = y_noiseless + rng.normal(0.0, noise_std, size=y_noiseless.shape)
else:
    y_true = y_noiseless


# Initialize or update model parameters in session state
fingerprint = config_fingerprint(hidden_units, activation_name, int(seed))
if "params" not in st.session_state or reset_weights or st.session_state.get("fingerprint") != fingerprint:
    st.session_state.params = initialize_parameters(hidden_units, rng)
    st.session_state.fingerprint = fingerprint
    st.session_state.loss_history = []
    st.session_state.trained_epochs = 0

if clear_history:
    st.session_state.loss_history = []
    st.session_state.trained_epochs = 0


# Train if requested
if train_now:
    for _ in range(int(epochs_per_click)):
        st.session_state.params, loss_value = train_one_batch(
            x_values=x_scaled,
            y_true=y_true,
            params=st.session_state.params,
            activation_name=activation_name,
            learning_rate=float(learning_rate),
        )
        st.session_state.loss_history.append(loss_value)
        st.session_state.trained_epochs += 1


# Predictions with current parameters
_, _, y_pred = forward_pass(x_scaled, st.session_state.params, activation_name)
current_loss = compute_loss(y_pred, y_true)


# Parameter explanations (main area)
st.subheader("Parameters")
st.markdown(
    """
- **Range R**: domain is [-R, R] for sampling input x.
- **Number of samples**: number of grid points between -R and R.
- **Noise std**: standard deviation of Gaussian noise added to the target values.
- **Hidden neurons**: width of the hidden layer; higher increases model capacity (max 128).
- **Learning rate**: gradient descent step size; larger is faster but can be unstable.
- **Epochs per Train**: optimization steps performed each time you click Train.
- **Reset weights**: reinitializes network parameters (fixed seed ensures determinism).
- **Custom expression f(x)**: NumPy-style expression using variable x (e.g., `x**3 - x`).

Plot shows sampled points (blue dots), the noiseless true function (light blue line), and the network output (red line).
"""
)

# Layout: plots side-by-side
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Function vs. Network Approximation")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        x_values.ravel(),
        y_noiseless.ravel(),
        label="True f(x) (noiseless)",
        color="#1f77b4",
        alpha=0.35,
        linewidth=1.5,
    )
    ax.scatter(
        x_values.ravel(),
        y_true.ravel(),
        s=12,
        color="#1f77b4",
        alpha=0.8,
        label="Samples",
        zorder=3,
        linewidths=0,
    )
    ax.plot(x_values.ravel(), y_pred.ravel(), label="Network y(x)", color="#d62728")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig, clear_figure=True)
    st.caption(
        f"Trained epochs: {st.session_state.trained_epochs}, MSE: {current_loss:.6f}"
    )

with right_col:
    st.subheader("Training Loss (MSE)")
    if st.session_state.loss_history:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(st.session_state.loss_history, color="#2ca02c")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE")
        ax2.set_yscale("log")
        ax2.grid(True, which="both", alpha=0.3)
        st.pyplot(fig2, clear_figure=True)
    else:
        st.info("Click 'Train' to begin optimizing the network.")


st.markdown(
    """
**Tips**

- Increase hidden neurons (up to 128) to improve capacity.
"""
)


