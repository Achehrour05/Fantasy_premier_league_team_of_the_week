# src/plotter.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from .config import SAVED_MODELS_DIR 

def plot_top_player_predictions(predictions_df: pd.DataFrame, top_n: int = 25):

    print(f"Generating plot for top {top_n} player predictions...")
    
    # Sort the DataFrame and select the top N players
    top_players = predictions_df.sort_values(by='predicted_points', ascending=False).head(top_n)
    
    # Create a descriptive label for the plot 
    top_players['player_label'] = top_players['web_name'] + \
                                  ' (' + top_players['position'] + ')' + \
                                  ' - £' + (top_players['now_cost'] / 10).astype(str) + 'm'

    # Create the plot
    plt.figure(figsize=(12, 10))
    sns.barplot(
        data=top_players,
        x='predicted_points',
        y='player_label',
        palette='viridis',
        orient='h' # Horizontal bar chart
    )
    
    plt.title(f'Top {top_n} Predicted FPL Scorers for Gameweek 1', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Points', fontsize=12)
    plt.ylabel('Player', fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    
    # Add the predicted score as a label on each bar
    for index, value in enumerate(top_players['predicted_points']):
        plt.text(value, index, f' {value:.2f}', va='center')
        
    plt.tight_layout() # Adjust layout to make sure everything fits
    
    plot_path = SAVED_MODELS_DIR / "top_player_predictions_gw1.png"
    plt.savefig(plot_path)
    print(f"Plot saved successfully to '{plot_path}'")
    
    plt.show()