Universal Approximation Demo (Streamlit)

This app visually demonstrates the Universal Approximation Theorem by fitting a 1-hidden-layer MLP (built from scratch with NumPy) to a target function you choose. Adjust the number of neurons and the activation to see how approximation improves.

## Setup (Windows PowerShell)

```powershell
cd "C:\Users\gdute\OneDrive\Documents\Dev\universal-approx"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
streamlit run streamlit_app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

## Notes

- You can type a custom function of `x` (NumPy syntax, e.g., `sin(2*x) + 0.3*cos(5*x)`).
- Use the sidebar to change hidden neurons, activation, learning rate, and more. Click "Train" to optimize the network for the selected number of epochs.
- Click "Reset weights" whenever you change the hidden size or want a fresh start.

