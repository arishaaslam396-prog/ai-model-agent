import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Stock Price Scenario Simulator",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Scenario Simulator")
st.caption("A beginner-friendly Monte Carlo model using Geometric Brownian Motion (GBM).")

with st.sidebar:
    st.header("Simulation Settings")
    start_price = st.number_input("Starting stock price", min_value=0.01, value=100.0, step=5.0)
    annual_return = st.slider("Expected annual return / drift (%)", -30, 50, 10) / 100
    volatility = st.slider("Annual volatility (%)", 1, 100, 20) / 100
    years = st.slider("Time period (years)", 1, 10, 1)
    simulations = st.select_slider("Number of simulated paths", options=[100, 500, 1000, 2500, 5000], value=1000)
    seed = st.number_input("Random seed (repeat same result)", min_value=0, max_value=999999, value=42)

    st.markdown("---")
    st.caption("Change the inputs to explore different scenarios.")

steps_per_year = 252
total_steps = years * steps_per_year
dt = 1 / steps_per_year
rng = np.random.default_rng(int(seed))
random_changes = rng.standard_normal((int(simulations), total_steps))

# GBM: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
increments = (annual_return - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * random_changes
paths = np.empty((int(simulations), total_steps + 1))
paths[:, 0] = start_price
paths[:, 1:] = start_price * np.exp(np.cumsum(increments, axis=1))
final_prices = paths[:, -1]
returns = (final_prices / start_price - 1) * 100

# Summary metrics
median_final = float(np.median(final_prices))
mean_final = float(np.mean(final_prices))
min_final = float(np.min(final_prices))
max_final = float(np.max(final_prices))
prob_up = float(np.mean(final_prices > start_price) * 100)
prob_down = float(np.mean(final_prices < start_price) * 100)
p5, p95 = np.percentile(final_prices, [5, 95])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Average final price", f"{mean_final:,.2f}")
c2.metric("Median final price", f"{median_final:,.2f}")
c3.metric("Chance of finishing higher", f"{prob_up:.1f}%")
c4.metric("Chance of finishing lower", f"{prob_down:.1f}%")

st.markdown("### Simulated price paths")
fig, ax = plt.subplots(figsize=(11, 5))
time_axis = np.linspace(0, years, total_steps + 1)
shown = min(int(simulations), 100)
for i in range(shown):
    ax.plot(time_axis, paths[i], linewidth=0.8, alpha=0.35)
ax.plot(time_axis, np.median(paths, axis=0), linewidth=2.5, label="Median path")
ax.set_xlabel("Time (years)")
ax.set_ylabel("Simulated stock price")
ax.set_title(f"{shown} sample paths out of {simulations:,} simulations")
ax.grid(alpha=0.25)
ax.legend()
st.pyplot(fig)
plt.close(fig)

left, right = st.columns(2)
with left:
    st.markdown("### Final-price distribution")
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.hist(final_prices, bins=35, edgecolor="white")
    ax2.axvline(start_price, linestyle="--", linewidth=2, label="Starting price")
    ax2.axvline(median_final, linestyle="-", linewidth=2, label="Median final price")
    ax2.set_xlabel("Final simulated price")
    ax2.set_ylabel("Number of simulations")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.2)
    st.pyplot(fig2)
    plt.close(fig2)

with right:
    st.markdown("### Risk range")
    st.write(f"**Lowest simulated final price:** {min_final:,.2f}")
    st.write(f"**Highest simulated final price:** {max_final:,.2f}")
    st.write(f"**5th percentile:** {p5:,.2f}")
    st.write(f"**95th percentile:** {p95:,.2f}")
    st.write(f"**Average simulated return:** {np.mean(returns):.2f}%")
    st.write(f"**Median simulated return:** {np.median(returns):.2f}%")

st.markdown("### Compare volatility scenarios")
scenario_rows = []
for label, vol in [("Low volatility", max(volatility * 0.5, 0.01)), ("Current volatility", volatility), ("High volatility", min(volatility * 1.5, 1.0))]:
    scenario_rng = np.random.default_rng(int(seed) + int(vol * 10000) + 7)
    z = scenario_rng.standard_normal((1500, total_steps))
    scenario_increments = (annual_return - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
    scenario_end = start_price * np.exp(np.sum(scenario_increments, axis=1))
    scenario_rows.append({
        "Scenario": label,
        "Volatility": f"{vol * 100:.1f}%",
        "Median final price": round(float(np.median(scenario_end)), 2),
        "5th percentile": round(float(np.percentile(scenario_end, 5)), 2),
        "95th percentile": round(float(np.percentile(scenario_end, 95)), 2),
        "Chance of finishing higher": f"{np.mean(scenario_end > start_price) * 100:.1f}%"
    })
st.dataframe(pd.DataFrame(scenario_rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("How to understand this model")
st.markdown(
    """
    - **Drift / expected return:** the assumed average yearly growth rate.
    - **Volatility:** how widely prices may fluctuate.
    - **Monte Carlo simulation:** repeats a mathematical process many times with random values.
    - **GBM:** a common mathematical model for creating hypothetical stock-price paths.
    """
)
st.warning("This is an educational scenario simulator, not a guaranteed forecast or investment advice. Actual market prices can behave differently from this model.")
