"""ETH version of the Kalshi predictor. Same code as streamlit_app.py, but runs as its own Streamlit app
(own memory, own database, own GitHub backup folder backup/eth/) so it never affects the BTC app."""
import os
import runpy

os.environ["APP_ASSET"] = "ETH"
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "streamlit_app.py"), run_name="__main__")
