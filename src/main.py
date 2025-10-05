# src/main.py
import pandas as pd
from . import data_loader, feature_engineering, train, team_optimizer
from .config import CURRENT_SEASON_DIR, SEASON_2024_2025_DIR

def main():
    """Main workflow to train a model and recommend the GW1 FPL squad."""
    print("--- Starting Gameweek 1 FPL Squad Recommendation Workflow ---")
    
    # Load All Historical Data (Previous Season)
    hist_perf = data_loader.load_data(SEASON_2024_2025_DIR, "playermatchstats")
    hist_matches = data_loader.load_data(SEASON_2024_2025_DIR, "matches")
    hist_playerstats = data_loader.load_data(SEASON_2024_2025_DIR, "playerstats")
    hist_teams = data_loader.load_data(SEASON_2024_2025_DIR, "teams")
    hist_players = data_loader.load_data(SEASON_2024_2025_DIR, "players")
    
    # Load All Current Season Data (Preseason + Any Available Matches)
    print("Loading current season data...")
    
    # Load GW0 data (preseason matches)
    gw0_dir = CURRENT_SEASON_DIR / "By Gameweek/GW0"
    try:
        gw0_perf = data_loader.load_data(gw0_dir, "playermatchstats")
        gw0_matches = data_loader.load_data(gw0_dir, "matches")
        gw0_playerstats = data_loader.load_data(gw0_dir, "playerstats")
        print(f"Loaded {len(gw0_perf)} GW0 (preseason) match records")
    except Exception as e:
        print(f"Warning: Could not load GW0 data: {e}")
        gw0_perf = pd.DataFrame()
        gw0_matches = pd.DataFrame()
        gw0_playerstats = pd.DataFrame()
    
    # Load friendlies data
    friendlies_dir = CURRENT_SEASON_DIR / "By Tournament/Friendlies/GW0"
    try:
        friendlies_perf = data_loader.load_data(friendlies_dir, "playermatchstats")
        friendlies_matches = data_loader.load_data(friendlies_dir, "matches")
        friendlies_playerstats = data_loader.load_data(friendlies_dir, "playerstats")
        print(f"Loaded {len(friendlies_perf)} friendly match records")
    except Exception as e:
        print(f"Warning: Could not load friendlies data: {e}")
        friendlies_perf = pd.DataFrame()
        friendlies_matches = pd.DataFrame()
        friendlies_playerstats = pd.DataFrame()
    
    # Load Community Shield data
    community_shield_dir = CURRENT_SEASON_DIR / "By Tournament/Community Shield/GW0"
    try:
        cs_perf = data_loader.load_data(community_shield_dir, "playermatchstats")
        cs_matches = data_loader.load_data(community_shield_dir, "matches")
        cs_playerstats = data_loader.load_data(community_shield_dir, "playerstats")
        print(f"Loaded {len(cs_perf)} Community Shield match records")
    except Exception as e:
        print(f"Warning: Could not load Community Shield data: {e}")
        cs_perf = pd.DataFrame()
        cs_matches = pd.DataFrame()
        cs_playerstats = pd.DataFrame()
    
    # Combine all training data
    print("Combining historical and preseason data...")
    
    # Combine performance data (Historical + All Current Season Data)
    all_perf_data = [hist_perf]
    if not gw0_perf.empty:
        all_perf_data.append(gw0_perf)
    if not friendlies_perf.empty:
        all_perf_data.append(friendlies_perf)
    if not cs_perf.empty:
        all_perf_data.append(cs_perf)
    combined_perf = pd.concat(all_perf_data, ignore_index=True)
    
    # Combine matches data
    all_matches_data = [hist_matches]
    if not gw0_matches.empty:
        all_matches_data.append(gw0_matches)
    if not friendlies_matches.empty:
        all_matches_data.append(friendlies_matches)
    if not cs_matches.empty:
        all_matches_data.append(cs_matches)
    combined_matches = pd.concat(all_matches_data, ignore_index=True)
    
    # Combine playerstats data (for training targets)
    all_playerstats_data = [hist_playerstats]
    if not gw0_playerstats.empty:
        all_playerstats_data.append(gw0_playerstats)
    if not friendlies_playerstats.empty:
        all_playerstats_data.append(friendlies_playerstats)
    if not cs_playerstats.empty:
        all_playerstats_data.append(cs_playerstats)
    combined_playerstats = pd.concat(all_playerstats_data, ignore_index=True)
    
    print(f"Total training records: {len(combined_playerstats)} (Historical: {len(hist_playerstats)}, Preseason: {len(combined_playerstats) - len(hist_playerstats)})")

    # Train a Model on Combined Data (Historical + Preseason)
    X_train, y_train = feature_engineering.create_features(
        combined_perf, combined_matches, combined_playerstats, hist_teams, hist_players, is_gw1_prediction=False
    )
    model = train.train_model(X_train, y_train)

    # Load Enhanced Current Season Data for Predictions
    current_players = data_loader.load_data(CURRENT_SEASON_DIR, "players")
    current_teams = data_loader.load_data(CURRENT_SEASON_DIR, "teams")
    current_playerstats = data_loader.load_data(CURRENT_SEASON_DIR, "playerstats")
    gw1_fixtures = data_loader.load_data(CURRENT_SEASON_DIR / "By Gameweek/GW1", "fixtures")
    
    # Load additional current season player data if available
    try:
        gw1_players = data_loader.load_data(CURRENT_SEASON_DIR / "By Gameweek/GW1", "players")
        print(f"Loaded {len(gw1_players)} GW1 player records with latest info")
        # Use GW1 specific player data if available (more up-to-date)
        if not gw1_players.empty:
            current_players = gw1_players
    except Exception as e:
        print(f"Using main season player data (GW1 specific not available)")
    
    # Load GW1 specific team data if available
    try:
        gw1_teams = data_loader.load_data(CURRENT_SEASON_DIR / "By Gameweek/GW1", "teams")
        print(f"Loaded {len(gw1_teams)} GW1 team records with latest ELO")
        # Use GW1 specific team data if available (most up-to-date ELO)
        if not gw1_teams.empty:
            current_teams = gw1_teams
    except Exception as e:
        print(f"Using main season team data (GW1 specific not available)")
    
    # Use combined performance data (historical + preseason) for more accurate predictions
    # This includes recent preseason form which is crucial for GW1 predictions
    # ( Use current_teams for updated ELO ratings, not historical teams)
    X_predict = feature_engineering.create_features(
        combined_perf, gw1_fixtures, current_playerstats, current_teams, current_players, 
        is_gw1_prediction=True
    )
    
    # Generate Predictions and Optimize Squad
    X_predict_final = X_predict[model.feature_names_in_]
    predictions = model.predict(X_predict_final)

    optimizer_df = X_predict.copy()
    optimizer_df['predicted_points'] = predictions
    
    # Final data cleaning before optimizer
    optimizer_df.dropna(subset=['player_id', 'predicted_points', 'now_cost', 'position', 'team_id'], inplace=True)
    
    optimal_squad = team_optimizer.build_optimal_squad(optimizer_df, budget=100.0)

    # Display the Final Team
    print("\n" + "="*50)
    print("      RECOMMENDED SQUAD FOR GAMEWEEK 1")
    print("      (Trained on Historical + Preseason Data)")
    print("="*50)
    display_cols = ['web_name', 'position', 'team_id', 'now_cost', 'predicted_points']
    optimal_squad['position'] = pd.Categorical(optimal_squad['position'], ["GKP", "DEF", "MID", "FWD"])
    print(optimal_squad[display_cols].sort_values(by=['position','predicted_points'], ascending=[True, False]).to_string(index=False))

if __name__ == '__main__':
    main()