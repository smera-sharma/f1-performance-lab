import os
import fastf1

# Ensure cache directory exists and configure FastF1 caching
# Using a relative path to data/raw from the backend directory
script_dir = os.path.dirname(os.path.abspath(__file__))
cache_dir = os.path.abspath(os.path.join(script_dir, "..", "data", "raw"))

print(f"Configuring FastF1 cache at: {cache_dir}")
os.makedirs(cache_dir, exist_ok=True)
fastf1.Cache.enable_cache(cache_dir)

# Load a recent race session (e.g., 2024 Monaco Grand Prix Race)
year = 2024
gp = 'Monaco'
session_type = 'R'

print(f"\nFetching {year} {gp} Grand Prix Session '{session_type}'...")
session = fastf1.get_session(year, gp, session_type)

print("Loading session data (excluding heavy telemetry/weather to speed up)...")
session.load(telemetry=False, weather=False, messages=False)

# Retrieve and print required details
event_name = session.event['EventName']
drivers = list(session.drivers)
driver_abbreviations = [session.get_driver(d)['Abbreviation'] for d in drivers]
num_laps = len(session.laps)
lap_columns = list(session.laps.columns)

print("\n" + "="*40)
print(" FASTF1 TEST SESSION DETAILS")
print("="*40)
print(f"Event Name:          {event_name}")
print(f"Drivers (Count: {len(drivers)}): {', '.join(driver_abbreviations)}")
print(f"Number of Laps:      {num_laps}")
print(f"Lap Data Columns ({len(lap_columns)}):")
for col in lap_columns:
    print(f"  - {col}")
print("="*40)
