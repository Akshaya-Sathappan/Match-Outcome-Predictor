import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------------------- Load Model ----------------------
pipe = pickle.load(open('pipe.pkl', 'rb'))

# ---------------------- Teams and Cities ----------------------
teams = [
    'Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
    'Rajasthan Royals', 'Delhi Capitals'
]

cities = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]

# ---------------------- App Title ----------------------
st.title("🏏 IPL Win Predictor")

# ---------------------- Team Selection ----------------------
col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("Select the Batting Team", sorted(teams))
with col2:
    bowling_team = st.selectbox("Select the Bowling Team", sorted(teams))

# ---------------------- Match Details ----------------------
selected_city = st.selectbox("Select Host City", sorted(cities))
target = st.number_input("Target Score", min_value=0, step=1)

col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input("Current Score", min_value=0, step=1)
with col4:
    overs = st.number_input("Overs Completed", min_value=0.0, max_value=20.0, step=0.1)
with col5:
    wickets_out = st.number_input("Wickets Lost", min_value=0, max_value=10, step=1)

# ---------------------- Prediction ----------------------
if st.button("Predict Probability"):
    # Calculate match stats
    runs_left = target - score
    balls_left = max(0, 120 - (overs * 6))  # Assuming T20 match
    wickets_left = max(0, 10 - wickets_out)
    current_run_rate = score / overs if overs > 0 else 0
    required_run_rate = (runs_left * 6) / balls_left if balls_left > 0 else 0

    # Prepare input for model
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [selected_city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets_left],
        'total_runs_x': [target],
        'crr': [current_run_rate],
        'rrr': [required_run_rate]
    })

    # Predict win/loss probability
    result = pipe.predict_proba(input_df)
    loss_prob = result[0][0]
    win_prob = result[0][1]

    st.subheader(f"{batting_team} → {win_prob*100:.0f}% chance to win")
    st.subheader(f"{bowling_team} → {loss_prob*100:.0f}% chance to win")

    # ---------------------- Win/Loss Probability Bar Chart ----------------------
    st.markdown("### Win/Loss Probability Chart")
    prob_df = pd.DataFrame({
        'Team': [batting_team, bowling_team],
        'Win Probability (%)': [win_prob*100, loss_prob*100]
    })

    fig, ax = plt.subplots()
    bars = ax.bar(prob_df['Team'], prob_df['Win Probability (%)'], color=['green', 'red'])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Probability (%)")
    ax.set_title("Match Win Probability")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.0f}%", ha='center', va='bottom')
    st.pyplot(fig)

    # ---------------------- Match Progress Visualization ----------------------
    st.markdown("### Match Progress vs Required Run Rate")
    overs_played = np.linspace(0, overs, int(overs*2)+1)  # simulate points every 0.5 over
    runs_scored_sim = overs_played * current_run_rate  # linear approximation of runs scored
    required_run_rate_line = np.full_like(overs_played, required_run_rate)  # constant required run rate

    fig2, ax2 = plt.subplots()
    ax2.plot(overs_played, runs_scored_sim, label="Projected Runs Scored", color='blue', marker='o')
    ax2.plot(overs_played, overs_played*required_run_rate/6, label="Required Runs", color='orange', linestyle='--')
    ax2.set_xlabel("Overs Completed")
    ax2.set_ylabel("Runs")
    ax2.set_title("Match Progress Visualization")
    ax2.legend()
    ax2.grid(True)
    st.pyplot(fig2)
