import pandas as pd
import numpy as np
from .config import TARGET_VARIABLE, MODEL_FEATURES

def create_features(perf, matches, playerstats, teams, players, is_gw1_prediction=False):
    """Creates enhanced feature set with better FPL-specific metrics."""
    print(f"Creating definitive features... (Prediction Mode: {is_gw1_prediction})")
    print(f"Performance data shape: {perf.shape}")
    print(f"Playerstats data shape: {playerstats.shape}")

    # Create all necessary lookup maps
    source_teams = teams
    source_players = players
    
    player_team_map = pd.merge(source_players[['player_id', 'team_code']], source_teams[['id', 'code']], left_on='team_code', right_on='code').set_index('player_id')['id']
    elo_map = source_teams.set_index('id')['elo']
    
    # Advanced historical performance summary with sophisticated FPL metrics
    season_minutes = perf.groupby('player_id')['minutes_played'].sum().rename('minutes_played_last_season')
    
    # Core attacking stats
    attacking_stats = ['goals', 'assists', 'xg', 'xa', 'total_shots', 'chances_created', 'shots_on_target', 'big_chances_missed']
    season_attacking = perf.groupby('player_id')[attacking_stats].sum().add_suffix('_last_season')
    
    # Defensive stats 
    defensive_stats = ['tackles_won', 'interceptions', 'blocks', 'clearances', 'headed_clearances', 'recoveries']
    season_defensive = perf.groupby('player_id')[defensive_stats].sum().add_suffix('_last_season')
    
    # Goalkeeper stats
    gk_stats = ['saves', 'goals_conceded', 'goals_prevented', 'sweeper_actions', 'high_claim']
    season_gk = perf.groupby('player_id')[gk_stats].sum().add_suffix('_last_season')
    
    # Advanced performance metrics
    advanced_stats = ['touches', 'touches_opposition_box', 'accurate_passes', 'final_third_passes', 
                     'accurate_crosses', 'accurate_long_balls', 'successful_dribbles', 'duels_won',
                     'aerial_duels_won', 'ground_duels_won', 'was_fouled', 'fouls_committed']
    season_advanced = perf.groupby('player_id')[advanced_stats].sum().add_suffix('_last_season')
    
    # Combine all historical stats
    season_summary = pd.merge(season_minutes, season_attacking, on='player_id', how='left')
    season_summary = pd.merge(season_summary, season_defensive, on='player_id', how='left')
    season_summary = pd.merge(season_summary, season_gk, on='player_id', how='left')
    season_summary = pd.merge(season_summary, season_advanced, on='player_id', how='left')
    
    # Calculate per-90 metrics for all stats
    all_stats = attacking_stats + defensive_stats + gk_stats + advanced_stats
    for stat in all_stats:
        season_summary[f'{stat}_per_90'] = np.where(
            season_summary['minutes_played_last_season'] > 0, 
            (season_summary[f'{stat}_last_season'] / season_summary['minutes_played_last_season']) * 90, 
            0
        )
    
    # Advanced consistency and reliability metrics
    games_played = perf.groupby('player_id')['match_id'].nunique().rename('games_played_last_season')
    season_summary = pd.merge(season_summary, games_played, on='player_id', how='left')
    
    # Calculate advanced consistency metrics (crucial for FPL)
    player_match_points = perf.groupby('player_id').agg({
        'goals': ['std', 'max', 'count'],
        'assists': ['std', 'max', 'count'], 
        'minutes_played': ['std', 'min', 'median'],
        'xg': ['std', 'median'],
        'xa': ['std', 'median'],
        'total_shots': ['std', 'max'],
        'saves': ['std', 'max'],
        'tackles_won': ['std', 'median'],
        'interceptions': ['std', 'median']
    }).round(3)
    
    player_match_points.columns = [
        'goals_consistency', 'max_goals_game', 'goal_scoring_games',
        'assists_consistency', 'max_assists_game', 'assist_games',
        'minutes_consistency', 'min_minutes_game', 'median_minutes',
        'xg_consistency', 'median_xg_game',
        'xa_consistency', 'median_xa_game', 
        'shots_consistency', 'max_shots_game',
        'saves_consistency', 'max_saves_game',
        'tackles_consistency', 'median_tackles_game',
        'interceptions_consistency', 'median_interceptions_game'
    ]
    season_summary = pd.merge(season_summary, player_match_points, on='player_id', how='left')
    
    # Advanced performance streaks and patterns
    def calculate_streaks(group):
        # Goal scoring streaks
        goal_games = (group['goals'] > 0).astype(int)
        current_goal_streak = 0
        max_goal_streak = 0
        for scored in goal_games:
            if scored:
                current_goal_streak += 1
                max_goal_streak = max(max_goal_streak, current_goal_streak)
            else:
                current_goal_streak = 0
        
        # Clean sheet streaks (for defenders/goalkeepers)
        clean_sheets = (group['goals_conceded'] == 0).astype(int)
        max_cs_streak = 0
        current_cs_streak = 0
        for cs in clean_sheets:
            if cs:
                current_cs_streak += 1
                max_cs_streak = max(max_cs_streak, current_cs_streak)
            else:
                current_cs_streak = 0
        
        return pd.Series({
            'max_goal_streak': max_goal_streak,
            'max_clean_sheet_streak': max_cs_streak,
            'goal_scoring_rate': goal_games.mean(),
            'clean_sheet_rate': clean_sheets.mean()
        })
    
    streak_stats = perf.groupby('player_id').apply(calculate_streaks)
    season_summary = pd.merge(season_summary, streak_stats, on='player_id', how='left')
    
    # Calculate injury/rotation risk (key FPL considerations)
    season_summary['injury_risk'] = np.where(season_summary['games_played_last_season'] < 30, 1, 0)
    season_summary['rotation_risk'] = np.where(season_summary['minutes_consistency'] > 30, 1, 0)
    season_summary['reliability_score'] = (season_summary['games_played_last_season'] / 38) * (season_summary['minutes_played_last_season'] / (38 * 90))
    
    # Advanced performance metrics
    season_summary['explosive_potential'] = season_summary['max_goals_game'] + season_summary['max_assists_game']
    season_summary['floor_performance'] = np.where(season_summary['games_played_last_season'] > 0,
                                                  season_summary['min_minutes_game'] / 90, 0)
    season_summary['ceiling_performance'] = season_summary['max_goals_game'] * 6 + season_summary['max_assists_game'] * 3  # FPL points
    
    # Seasonal performance trends (early vs late season)
    perf_sorted = perf.sort_values(['player_id', 'match_id'])
    first_half = perf_sorted.groupby('player_id').head(19)  # First 19 games
    second_half = perf_sorted.groupby('player_id').tail(19)  # Last 19 games
    
    first_half_stats = first_half.groupby('player_id')[['goals', 'assists', 'minutes_played']].mean().add_suffix('_first_half')
    second_half_stats = second_half.groupby('player_id')[['goals', 'assists', 'minutes_played']].mean().add_suffix('_second_half')
    
    season_summary = pd.merge(season_summary, first_half_stats, on='player_id', how='left')
    season_summary = pd.merge(season_summary, second_half_stats, on='player_id', how='left')
    
    # Performance improvement/decline trends
    season_summary['goals_trend'] = season_summary['goals_second_half'] - season_summary['goals_first_half']
    season_summary['assists_trend'] = season_summary['assists_second_half'] - season_summary['assists_first_half']
    season_summary['minutes_trend'] = season_summary['minutes_played_second_half'] - season_summary['minutes_played_first_half']
    
    # FPL-specific metrics from playerstats
    # Handle cases where 'gw' column might not exist (preseason data)
    if 'gw' in playerstats.columns:
        fpl_summary = playerstats.sort_values('gw').drop_duplicates('id', keep='last')
    else:
        # For preseason data, just take the latest entry per player
        fpl_summary = playerstats.drop_duplicates('id', keep='last')
    
    penalty_map = fpl_summary.set_index('id')['penalties_order'].fillna(0) if 'penalties_order' in fpl_summary.columns else pd.Series(dtype=float)
    total_points_map = fpl_summary.set_index('id')['total_points'].fillna(0) if 'total_points' in fpl_summary.columns else pd.Series(dtype=float)
    form_map = fpl_summary.set_index('id')['form'].fillna(0) if 'form' in fpl_summary.columns else pd.Series(dtype=float)
    selected_by_map = fpl_summary.set_index('id')['selected_by_percent'].fillna(0) if 'selected_by_percent' in fpl_summary.columns else pd.Series(dtype=float)
    
    # Merge with player info
    player_history = pd.merge(season_summary, players[['player_id', 'position']], on='player_id', how='left')

    # Build the main DataFrame
    if is_gw1_prediction:
        df = pd.merge(players, playerstats[['id', 'now_cost', 'selected_by_percent', 'form']], 
                     left_on='player_id', right_on='id', how='left')
    else:
        df = playerstats.copy()

    # Add Context to the DataFrame
    player_id_col = 'player_id' if is_gw1_prediction else 'id'
    df['team_id'] = df[player_id_col].map(player_team_map)
    df = pd.merge(df, player_history, left_on=player_id_col, right_on='player_id', how='left', suffixes=('', '_hist'))
    
    # Fix position handling 
    if 'position_hist' in df.columns:
        df['position'] = df['position'].fillna(df['position_hist'])
    
    position_mapping = {
        'Goalkeeper': 'GKP',
        'Defender': 'DEF', 
        'Midfielder': 'MID',
        'Forward': 'FWD'
    }
    df['position'] = df['position'].map(position_mapping).fillna(df['position'])
    
    if df['position'].isna().any():
        print(f"Warning: {df['position'].isna().sum()} players missing position data")
        df['position'] = df['position'].fillna('MID')
    
    df['penalties_order_last_season'] = df[player_id_col].map(penalty_map)
    df['total_points_last_season'] = df[player_id_col].map(total_points_map)
    df['form_last_season'] = df[player_id_col].map(form_map)
    df['ownership_last_season'] = df[player_id_col].map(selected_by_map)

    # Create fixture context
    home_fixtures = matches[['gameweek', 'home_team', 'home_team_elo', 'away_team_elo']].rename(columns={'home_team': 'team_id'})
    home_fixtures['is_home'] = 1
    home_fixtures['opponent_elo'] = home_fixtures['away_team_elo']
    home_fixtures['team_elo'] = home_fixtures['home_team_elo']
    
    away_fixtures = matches[['gameweek', 'away_team', 'home_team_elo', 'away_team_elo']].rename(columns={'away_team': 'team_id'})
    away_fixtures['is_home'] = 0
    away_fixtures['opponent_elo'] = away_fixtures['home_team_elo']
    away_fixtures['team_elo'] = away_fixtures['away_team_elo']
    
    all_fixtures = pd.concat([home_fixtures, away_fixtures], ignore_index=True)
    
    merge_on_gw = 'gameweek' if is_gw1_prediction else 'gw'
    if is_gw1_prediction: 
        df['gameweek'] = 1
    else:
        all_fixtures = all_fixtures.rename(columns={'gameweek': 'gw'})
    
    df = pd.merge(df, all_fixtures[['team_id', merge_on_gw, 'is_home', 'opponent_elo', 'team_elo']], 
                 on=['team_id', merge_on_gw], how='left')
    
    # Calculate fixture difficulty
    df['elo_difference'] = df['team_elo'] - df['opponent_elo']
    df['fixture_difficulty'] = np.where(df['elo_difference'] > 100, 1,  # Easy
                                       np.where(df['elo_difference'] > -100, 2, 3))  # Medium, Hard
    
    # Team strength features
    df['team_attack_strength'] = np.where(df['is_home'] == 1,
                                         df['team_id'].map(teams.set_index('id')['strength_attack_home']),
                                         df['team_id'].map(teams.set_index('id')['strength_attack_away']))
    
    df['team_defense_strength'] = np.where(df['is_home'] == 1,
                                          df['team_id'].map(teams.set_index('id')['strength_defence_home']),
                                          df['team_id'].map(teams.set_index('id')['strength_defence_away']))

    # Create advanced position-specific and contextual features
    df = pd.concat([df, pd.get_dummies(df['position'], prefix='pos')], axis=1)
    
    # Advanced value and efficiency metrics
    df['value_per_point'] = np.where(df['total_points_last_season'] > 0, 
                                    df['now_cost'] / df['total_points_last_season'], 
                                    df['now_cost'])
    
    df['points_per_million'] = np.where(df['now_cost'] > 0, df['total_points_last_season'] / df['now_cost'], 0)
    df['xg_efficiency'] = np.where(df['xg_per_90'] > 0, df['goals_per_90'] / df['xg_per_90'], 0)
    df['xa_efficiency'] = np.where(df['xa_per_90'] > 0, df['assists_per_90'] / df['xa_per_90'], 0)
    
    # Starter probability and reliability
    df['was_starter_last_season'] = np.where(df['minutes_played_last_season'] > (0.6 * 38 * 90), 1, 0)
    df['games_per_season'] = np.where(df['games_played_last_season'] > 0, df['games_played_last_season'], 0)
    df['minutes_per_game'] = np.where(df['games_played_last_season'] > 0, 
                                     df['minutes_played_last_season'] / df['games_played_last_season'], 0)
    
    # Position-specific advanced metrics
    # For attackers: goal threat and creativity
    df['goal_threat_score'] = df['xg_per_90'] + (df['shots_on_target_per_90'] * 0.3) + (df['touches_opposition_box_per_90'] * 0.1)
    df['creativity_score'] = df['xa_per_90'] + (df['chances_created_per_90'] * 0.5) + (df['final_third_passes_per_90'] * 0.1)
    
    # For defenders: defensive solidity + attacking threat
    df['defensive_score'] = (df['tackles_won_per_90'] + df['interceptions_per_90'] + 
                           df['blocks_per_90'] + df['clearances_per_90']) * 0.25
    df['attacking_defender_score'] = df['goals_per_90'] + df['assists_per_90'] + (df['accurate_crosses_per_90'] * 0.1)
    
    # For goalkeepers: save performance and clean sheet potential
    df['gk_performance_score'] = df['saves_per_90'] + (df['goals_prevented_per_90'] * 2) + df['sweeper_actions_per_90']
    df['clean_sheet_potential'] = np.where(df['goals_conceded_per_90'] > 0, 1 / df['goals_conceded_per_90'], 5)
    
    # Fixture-specific adjustments
    df['home_advantage'] = np.where(df['is_home'] == 1, 1.1, 0.9)  # 10% boost for home games
    df['fixture_adjusted_xg'] = df['xg_per_90'] * df['home_advantage'] * (df['team_attack_strength'] / 1000)
    df['fixture_adjusted_xa'] = df['xa_per_90'] * df['home_advantage'] * (df['team_attack_strength'] / 1000)
    
    # Ownership and differential potential
    df['differential_potential'] = np.where(df['ownership_last_season'] < 10, 1.2,  # Low owned = differential
                                          np.where(df['ownership_last_season'] < 25, 1.0, 0.8))  # High owned = template
    
    # Form and momentum indicators
    df['form_momentum'] = np.where(df['form_last_season'] > 5, 1.1,  # Good form boost
                                 np.where(df['form_last_season'] < 3, 0.9, 1.0))  # Poor form penalty
    
    # Set piece threat 
    df['set_piece_threat'] = (df['penalties_order_last_season'] * 3) + (df['accurate_crosses_per_90'] * 0.2)
    
    # Injury and rotation concerns
    df['availability_score'] = (1 - df['injury_risk']) * (1 - df['rotation_risk']) * df['reliability_score']
    
    # Price change momentum (for future gameweeks)
    df['price_momentum'] = np.where(df['ownership_last_season'] > df['ownership_last_season'].median(), 1.05, 0.95)
    
    # Position-specific bonus point potential
    df['bonus_potential'] = np.where(df['position'] == 'GKP', df['saves_per_90'] * 0.1,
                           np.where(df['position'] == 'DEF', (df['defensive_score'] + df['attacking_defender_score']) * 0.3,
                           np.where(df['position'] == 'MID', (df['creativity_score'] + df['goal_threat_score']) * 0.2,
                                   df['goal_threat_score'] * 0.4)))  # FWD
    
    # Team context features
    df['team_form_impact'] = df['team_attack_strength'] / 1000 * df['form_momentum']
    df['opponent_weakness'] = (2000 - df['opponent_elo']) / 1000  # Higher when opponent is weaker
    

    # Multi-gameweek fixture difficulty (next 3-5 games)
    df['fixture_swing'] = np.where(df['elo_difference'] > 200, 1.3,  # Very easy
                          np.where(df['elo_difference'] > 100, 1.15,  # Easy  
                          np.where(df['elo_difference'] > -100, 1.0,  # Average
                          np.where(df['elo_difference'] > -200, 0.85, 0.7))))  # Hard, Very hard
    
    # Home/Away performance differential
    df['venue_advantage'] = np.where(df['is_home'] == 1, 
                                    df['team_attack_strength'] - df['team_defense_strength'], 
                                    df['team_defense_strength'] - df['team_attack_strength'])
    
    # Expected vs Actual performance gaps
    df['xg_overperformance'] = df['goals_per_90'] - df['xg_per_90']
    df['xa_overperformance'] = df['assists_per_90'] - df['xa_per_90']
    df['combined_overperformance'] = df['xg_overperformance'] + df['xa_overperformance']
    
    # Shot conversion rates and quality
    df['shot_conversion_rate'] = np.where(df['total_shots_per_90'] > 0, 
                                         df['goals_per_90'] / df['total_shots_per_90'], 0)
    df['shot_accuracy'] = np.where(df['total_shots_per_90'] > 0,
                                  df['shots_on_target_per_90'] / df['total_shots_per_90'], 0)
    df['shot_quality'] = np.where(df['shots_on_target_per_90'] > 0,
                                 df['goals_per_90'] / df['shots_on_target_per_90'], 0)
    
    # Team dependency (how much team relies on this player)
    team_totals = df.groupby('team_id').agg({
        'goals_per_90': 'sum',
        'assists_per_90': 'sum', 
        'xg_per_90': 'sum',
        'xa_per_90': 'sum'
    }).add_suffix('_team_total')
    
    df = pd.merge(df, team_totals, on='team_id', how='left')
    
    df['goal_share'] = np.where(df['goals_per_90_team_total'] > 0,
                               df['goals_per_90'] / df['goals_per_90_team_total'], 0)
    df['assist_share'] = np.where(df['assists_per_90_team_total'] > 0,
                                 df['assists_per_90'] / df['assists_per_90_team_total'], 0)
    df['xg_share'] = np.where(df['xg_per_90_team_total'] > 0,
                             df['xg_per_90'] / df['xg_per_90_team_total'], 0)
    df['xa_share'] = np.where(df['xa_per_90_team_total'] > 0,
                             df['xa_per_90'] / df['xa_per_90_team_total'], 0)
    
    df['team_involvement'] = df['goal_share'] + df['assist_share'] + df['xg_share'] + df['xa_share']
    
    # Recent form vs season average
    df['form_vs_season'] = np.where(df['total_points_last_season'] > 0,
                                   df['form_last_season'] / (df['total_points_last_season'] / 38), 1)
    
    # Performance volatility (risk/reward)
    df['performance_volatility'] = (df['goals_consistency'] + df['assists_consistency']) / 2
    df['high_ceiling_low_floor'] = df['explosive_potential'] * (1 + df['performance_volatility'])
    
    # Position-specific advanced metrics
    df['attacking_returns_per_90'] = df['goals_per_90'] + df['assists_per_90']
    df['expected_returns_per_90'] = df['xg_per_90'] + df['xa_per_90']
    df['returns_consistency'] = np.where(df['expected_returns_per_90'] > 0,
                                        df['attacking_returns_per_90'] / df['expected_returns_per_90'], 0)
    
    # Defensive returns 
    df['cbit_score'] = (df['clearances_per_90'] + df['blocks_per_90'] + 
                       df['interceptions_per_90'] + df['tackles_won_per_90']) / 4
    
    # Template vs differential classification
    df['is_template'] = np.where(df['ownership_last_season'] > 30, 1, 0)
    df['is_differential'] = np.where(df['ownership_last_season'] < 5, 1, 0)
    df['ownership_tier'] = np.where(df['ownership_last_season'] > 50, 4,  # Premium template
                           np.where(df['ownership_last_season'] > 30, 3,  # Template
                           np.where(df['ownership_last_season'] > 10, 2,  # Popular
                                   1)))  # Differential
    
    # INJURY AND ROTATION ADVANCED ANALYSIS 
    # Minutes distribution analysis
    df['minutes_reliability'] = np.where(df['minutes_consistency'] < 20, 1.2,  # Very reliable
                                np.where(df['minutes_consistency'] < 35, 1.0,  # Reliable
                                        0.8))  # Rotation risk
    
    # Seasonal durability
    df['durability_score'] = (df['games_played_last_season'] / 38) * df['minutes_reliability']
    
    # PRICE AND VALUE ADVANCED METRICS 
    # Price efficiency across positions
    position_avg_cost = df.groupby('position')['now_cost'].mean()
    df['cost_vs_position_avg'] = df.apply(lambda x: x['now_cost'] / position_avg_cost[x['position']], axis=1)
    
    # Value tiers
    df['value_tier'] = np.where(df['points_per_million'] > 15, 4,  # Excellent value
                       np.where(df['points_per_million'] > 12, 3,  # Good value
                       np.where(df['points_per_million'] > 8, 2,   # Fair value
                               1)))  # Poor value
    
    # MATCHUP-SPECIFIC FEATURES 
    # Historical performance vs similar opponents
    df['vs_similar_elo_performance'] = np.where(df['opponent_elo'] > 1600, 
                                               df['goals_per_90'] * 0.8,  # vs strong teams
                                               df['goals_per_90'] * 1.2)  # vs weak teams
    
    # BONUS POINTS PREDICTION 
    # BPS components modeling
    df['bps_attacking'] = (df['goals_per_90'] * 24 + df['assists_per_90'] * 18 + 
                          df['shots_on_target_per_90'] * 2)
    df['bps_defensive'] = (df['tackles_won_per_90'] * 2 + df['interceptions_per_90'] * 3 + 
                          df['blocks_per_90'] * 2 + df['clearances_per_90'] * 1)
    df['bps_passing'] = df['accurate_passes_per_90'] * 0.5
    df['estimated_bps'] = df['bps_attacking'] + df['bps_defensive'] + df['bps_passing']
    
    # CAPTAINCY POTENTIAL 
    # Factors that make good captains
    df['captaincy_score'] = (df['attacking_returns_per_90'] * 2 + 
                           df['fixture_swing'] + 
                           df['reliability_score'] + 
                           df['home_advantage'] - 1) * df['minutes_reliability']
    
    # SEASON CONTEXT
    # Early season vs established form
    df['early_season_boost'] = np.where(df['games_played_last_season'] < 10, 1.1, 1.0)
    
    # ADVANCED RISK METRICS 
    df['injury_adjusted_points'] = df['total_points_last_season'] * df['availability_score']
    df['risk_adjusted_value'] = df['points_per_million'] * df['durability_score']
    
    # TEAM TACTICAL FEATURES
    # Playing style impact
    df['possession_player'] = np.where(df['accurate_passes_per_90'] > 40, 1, 0)
    df['direct_player'] = np.where(df['successful_dribbles_per_90'] > 2, 1, 0)
    df['aerial_threat'] = np.where(df['aerial_duels_won_per_90'] > 3, 1, 0)
    
    # Fill missing values
    df = df.fillna(0)
    
    # Ensure all required features exist
    for col in MODEL_FEATURES:
        if col not in df.columns: 
            df[col] = 0

    if is_gw1_prediction:
        return df
    else:
        return df[MODEL_FEATURES], df[TARGET_VARIABLE]