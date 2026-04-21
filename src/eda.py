import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/tmdb_5000_movies.csv")

df[['budget','popularity','runtime','vote_average']].hist()
plt.show()
