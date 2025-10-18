# Universal Approximation Theorem Visual Playground

Try it here: https://uat-playground.streamlit.app/

This is a Streamlit web app that allows users to explore the Universal Approximation Theorem visually, by fitting a variable-width, 1-hidden-layer feedforward neural network to an arbitrary smooth, continuous function over a bounded domain. 

The app provides an automated mode that uses backpropagation and gradient descent to fit the model to points sampled from the target function, with optional noise. It also provides a manual mode that directly exposes the parameters so that users can attempt to fit the model to the target function manually. 


## Running locally

Clone the repo, create a virtual environment and run `pip install -r requirements.txt` to install the required dependencies.

Then run `streamlit run streamlit_app.py` to start the Streamlit app, and open the URL shown in the terminal (usually `http://localhost:8501`).
