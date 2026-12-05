import pandas as pd

p = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)["Global_active_power"]
print(p["2009-06-09 00:00"], p["2009-06-08 00:00"], p["2009-06-03 00:00"], p["2009-06-09 23:00"])