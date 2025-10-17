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


def compute_noiseless_target(function_choice: str, custom_expression: str, x: np.ndarray) -> np.ndarray:
    """Return the noiseless target values for the given x grid.

    This mirrors the function selection used in the UI, but can be applied to any
    resolution of x so plotting can use a dense grid independent of sample count.
    """
    try:
        if function_choice == "Sine":
            return np.sin(x)
        elif function_choice == "Polynomial x":
            return x
        elif function_choice == "Polynomial x^2":
            return x ** 2
        elif function_choice == "Polynomial x^3 - x":
            return x ** 3 - x
        elif function_choice == "Polynomial x^5 - 10x^3 + 9x":
            return x ** 5 - 10 * (x ** 3) + 9 * x
        elif function_choice == "Polynomial (x-1)(x+1)(x-2)":
            return (x - 1.0) * (x + 1.0) * (x - 2.0)
        else:
            return evaluate_custom_expression(custom_expression, x)
    except Exception as exc:
        st.error(f"Error in custom expression: {exc}")
        return np.zeros_like(x)


# -----------------------------
# Streamlit UI and orchestration
# -----------------------------
st.set_page_config(page_title="UAT Playground", layout="wide")
st.title("Universal Approximation Theorem Visual Playground")
st.write(
    "Explore the Universal Approximation Theorem using a 1-hidden-layer feedforward neural network to approximate a target function.  \n"
    "The theorem states that, given enough neurons, such a network can approximate any continuous function to any degree of accuracy.  \n"
    "Importantly, the theorem only guarantees the existence of a set of model parameters that achieve the above - it does not provide or guarantee a method to find it.  \n"
    "Thankfully, backpropagation and gradient descent have proven remarkably effective at finding such parameters for a wide range of functions and domains.\
    Try your hand at manual mode to experience firsthand just how much of a difference these methods make."
)


def config_fingerprint(hidden_units: int, activation_name: str, seed: int) -> str:
    return hashlib.sha256(f"{hidden_units}|{activation_name}|{seed}".encode("utf-8")).hexdigest()


with st.sidebar:
    # Mode selector at the very top
    mode = st.radio(
        "Mode",
        [
            "Auto",
            "Manual",
        ],
        index=0,
    )

    # Data section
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

    # Show custom expression input only when selected
    custom_expression = ""
    if function_choice == "Custom expression":
        custom_expression = st.text_input(
            "Custom expression f(x)",
            value=st.session_state.get("custom_expression_value", "sin(2*x) + 0.3*cos(5*x)"),
            help="NumPy syntax, variable is x",
            key="custom_expression_value",
        )

    # Symmetric domain control: x in [-R, R]
    R = st.number_input("Range R (domain: [-R, R])", value=3.0, min_value=0.5, max_value=10.0, step=0.5)
    x_min = -float(R)
    x_max = float(R)

    if mode == "Auto":
        num_points = int(st.number_input("Number of samples (max 512)", value=int(st.session_state.get("num_points_input", 64)), min_value=1, max_value=512, step=32, key="num_points_input"))
        noise_std = st.number_input("Noise std (added to target)", value=float(st.session_state.get("noise_std_input", 0.0)), min_value=0.0, max_value=0.5, step=0.01, key="noise_std_input")
    else:
        # Hidden in manual mode; use last chosen values or defaults
        num_points = int(st.session_state.get("num_points_input", 64))
        noise_std = float(st.session_state.get("noise_std_input", 0.0))

    # Network section after Data
    st.header("Network")
    activation_name = "ReLU"  # enforced
    hidden_units = int(st.number_input("Hidden neurons (max 128)", value=32, min_value=1, max_value=128, step=1))
    seed = 42  # fixed seed

    # Controls differ per mode
    if mode == "Auto":
        learning_rate = st.number_input("Learning rate", value=0.05, min_value=0.0001, max_value=1.0, step=0.01, format="%f")
        epochs_per_click = int(st.number_input("Epochs per Train", value=200, min_value=10, max_value=5000, step=10))

        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            reset_weights = st.button("Reset weights")
        with col_btn2:
            train_now = st.button("Train")
        with col_btn3:
            clear_history = st.button("Clear loss history")
    else:
        # Manual mode controls
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            reset_manual = st.button("Reset manual params")
        with col_m2:
            include_out = st.checkbox("Include output weights + bias", value=st.session_state.get("manual_use_out", False))
        st.session_state.manual_use_out = bool(include_out)


# Prepare data
rng = np.random.default_rng(int(seed))
x_values = np.linspace(x_min, x_max, int(num_points), dtype=np.float64).reshape(-1, 1)
# Scale inputs to [-1, 1] based on symmetric range R
x_scaled = x_values / max(abs(x_max), 1e-12)

# Dense plotting grid for true function (decoupled from training samples)
x_plot_values = np.linspace(x_min, x_max, 1000, dtype=np.float64).reshape(-1, 1)

# Noiseless target on both sample grid and dense plot grid
y_noiseless_samples = compute_noiseless_target(function_choice, custom_expression, x_values)
y_noiseless_plot = compute_noiseless_target(function_choice, custom_expression, x_plot_values)

if noise_std > 0.0:
    y_true = y_noiseless_samples + rng.normal(0.0, noise_std, size=y_noiseless_samples.shape)
else:
    y_true = y_noiseless_samples


# Initialize/handle parameters based on mode
if mode == "Auto":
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
    if 'train_now' in locals() and train_now:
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
else:
    # Manual mode: maintain a simple dataframe for per-neuron params
    manual_neuron_count_changed = st.session_state.get("manual_hidden_units") != hidden_units
    if manual_neuron_count_changed or "manual_w1" not in st.session_state or ('reset_manual' in locals() and reset_manual):
        st.session_state.manual_w1 = [1.0] * hidden_units
        st.session_state.manual_b1 = [0.0] * hidden_units
        st.session_state.manual_hidden_units = hidden_units
        if st.session_state.get("manual_use_out", False):
            st.session_state.manual_w2 = [1.0] * hidden_units
        else:
            st.session_state.manual_w2 = []
        st.session_state.manual_b2 = 0.0

    # Ensure arrays reflect toggle state and current hidden_units length
    if st.session_state.get("manual_use_out", False):
        if len(st.session_state.get("manual_w2", [])) != hidden_units:
            st.session_state.manual_w2 = [1.0] * hidden_units
    else:
        st.session_state.manual_w2 = []
    # Manual prediction will be computed after rendering controls (to the right of plot)


plot_container = st.container()

# Render plot and, in manual mode, show controls to the right
with plot_container:
    left_col, right_col = st.columns(2)

    if mode == "Manual":
        # First render controls on the right and compute prediction
        with right_col:
            st.subheader("Manual parameters per hidden neuron")
            st.markdown("Enter one input weight w1 and one bias b1 per hidden neuron. Optional: output weights w2 and output bias b2.")
            include_out_now = st.session_state.get("manual_use_out", False)
            for i in range(hidden_units):
                cols = st.columns(3 if include_out_now else 2)
                w_val = cols[0].number_input(
                    f"w1[{i}]",
                    value=float(st.session_state.manual_w1[i] if i < len(st.session_state.manual_w1) else 1.0),
                    step=0.1,
                    format="%f",
                    key=f"manual_w1_{i}",
                )
                b_val = cols[1].number_input(
                    f"b1[{i}]",
                    value=float(st.session_state.manual_b1[i] if i < len(st.session_state.manual_b1) else 0.0),
                    step=0.1,
                    format="%f",
                    key=f"manual_b1_{i}",
                )
                if i < len(st.session_state.manual_w1):
                    st.session_state.manual_w1[i] = float(w_val)
                if i < len(st.session_state.manual_b1):
                    st.session_state.manual_b1[i] = float(b_val)
                if include_out_now:
                    w2_val = cols[2].number_input(
                        f"w2[{i}]",
                        value=float(st.session_state.manual_w2[i] if i < len(st.session_state.manual_w2) else 1.0),
                        step=0.1,
                        format="%f",
                        key=f"manual_w2_{i}",
                    )
                    if i < len(st.session_state.manual_w2):
                        st.session_state.manual_w2[i] = float(w2_val)
            if include_out_now:
                st.session_state.manual_b2 = st.number_input(
                    "Output bias b2",
                    value=float(st.session_state.get("manual_b2", 0.0)),
                    step=0.1,
                    format="%f",
                )

            # Compute prediction after controls update
            w1 = np.asarray(st.session_state.manual_w1[:hidden_units], dtype=np.float64)
            b1 = np.asarray(st.session_state.manual_b1[:hidden_units], dtype=np.float64)
            z = x_scaled @ w1.reshape(1, -1) + b1.reshape(1, -1)
            hidden = np.maximum(0.0, z)
            if include_out_now and len(st.session_state.manual_w2) == hidden_units:
                w2 = np.asarray(st.session_state.manual_w2, dtype=np.float64)
                b2 = float(st.session_state.get("manual_b2", 0.0))
                y_pred = hidden @ w2.reshape(-1, 1) + b2
            else:
                y_pred = np.sum(hidden, axis=1, keepdims=True)
            current_loss = compute_loss(y_pred, y_true)

        # Now draw the plot using the updated manual prediction
        with left_col:
            st.subheader("Target Function vs. Network Approximation")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                x_plot_values.ravel(),
                y_noiseless_plot.ravel(),
                label="True f(x) (noiseless)",
                color="#1f77b4",
                alpha=0.35,
                linewidth=1.5,
            )
            ax.plot(x_values.ravel(), y_pred.ravel(), label="Network y(x)", color="#d62728")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            # Fix y-range to the real function values in manual mode
            y_min_real = float(np.min(y_noiseless_plot))
            y_max_real = float(np.max(y_noiseless_plot))
            y_span = y_max_real - y_min_real
            y_pad = 0.25 * y_span if y_span > 0 else 0.5
            ax.set_ylim(y_min_real - y_pad, y_max_real + y_pad)
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig, clear_figure=True)
            st.caption(f"MSE: {current_loss:.6f}")
            st.subheader("Manual Mode Settings")
            st.markdown(
                """
- **Target function**: the function to approximate.
- **Custom expression f(x)**: NumPy-style expression using variable x (e.g., `x**3 - x`), if *Target function* is set to "Custom expression".
- **Range R**: target function domain is [-R, R].
- **Hidden neurons**: width (number of neurons) of the hidden layer; higher increases model capacity (max 128).
- **Reset manual params**: resets the manual parameters (weights and biases) to the default values.
- **Include output weights + bias**: exposes the output weights and bias as settable manual parameters.
- **For each hidden neuron**:
    - **w1[i]**: weight from the input to the i-th hidden neuron.
    - **b1[i]**: bias for the i-th hidden neuron.
    - **w2[i]**: weight from the i-th hidden neuron to the output.
    - **b2**: bias for the output.
"""
            )

    else:
        # Auto mode: plot on left, training loss on right
        with left_col:
            st.subheader("Target Function vs. Network Approximation")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                x_plot_values.ravel(),
                y_noiseless_plot.ravel(),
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
                f"Total rained epochs: {st.session_state.trained_epochs}, MSE: {current_loss:.6f}"
            )
            st.subheader("Auto Mode Settings")
            st.markdown(
                """
- **Target function**: the function to approximate.
- **Custom expression f(x)**: NumPy-style expression using variable x (e.g., `x**3 - x`), if *Target function* is set to "Custom expression".
- **Range R**: domain is [-R, R] for sampling input x.
- **Number of samples**: number of grid points between -R and R.
- **Noise std**: standard deviation of Gaussian noise added to the target values.
- **Hidden neurons**: width (number of neurons) of the hidden layer; higher increases model capacity (max 128).
- **Learning rate**: gradient descent step size; larger is faster but can be unstable.
- **Epochs per Train**: number of optimization steps performed each time you click Train.
- **Reset weights**: reinitializes network parameters.
- **Train**: run *Epochs per Train* model training steps to optimize the network parameters.
- **Clear loss history**: clears the loss history.
"""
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
