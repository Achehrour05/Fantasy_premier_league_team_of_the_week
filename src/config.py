# src/config.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
SEASON_2024_2025_DIR = DATA_DIR / "2024-2025"
CURRENT_SEASON_DIR = DATA_DIR / "2025-2026"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_VARIABLE = 'event_points'

MODEL_FEATURES = [
    'now_cost',
    'is_home',
    
    'opponent_elo',
    'team_elo',
    'elo_difference',
    'fixture_difficulty',
    'team_attack_strength',
    'team_defense_strength',
    'home_advantage',
    'opponent_weakness',
    'fixture_swing',
    'venue_advantage',
    
    'minutes_played_last_season',
    'games_played_last_season',
    'was_starter_last_season',
    'minutes_per_game',
    'injury_risk',
    'rotation_risk',
    'reliability_score',
    'availability_score',
    'minutes_reliability',
    'durability_score',
    
    # ATTACKING METRICS (Per 90) 
    'goals_per_90',
    'assists_per_90',
    'xg_per_90',
    'xa_per_90',
    'total_shots_per_90',
    'shots_on_target_per_90',
    'chances_created_per_90',
    'big_chances_missed_per_90',
    'touches_opposition_box_per_90',
    'successful_dribbles_per_90',
    'attacking_returns_per_90',
    'expected_returns_per_90',
    
    # DEFENSIVE METRICS (Per 90)
    'tackles_won_per_90',
    'interceptions_per_90',
    'blocks_per_90',
    'clearances_per_90',
    'headed_clearances_per_90',
    'recoveries_per_90',
    'cbit_score',
    
    # GOALKEEPER METRICS (Per 90)
    'saves_per_90',
    'goals_conceded_per_90',
    'goals_prevented_per_90',
    'sweeper_actions_per_90',
    'high_claim_per_90',
    
    # PERFORMANCE METRICS
    'touches_per_90',
    'accurate_passes_per_90',
    'final_third_passes_per_90',
    'accurate_crosses_per_90',
    'accurate_long_balls_per_90',
    'duels_won_per_90',
    'aerial_duels_won_per_90',
    'ground_duels_won_per_90',
    'was_fouled_per_90',
    'fouls_committed_per_90',
    
    # CONSISTENCY METRICS
    'goals_consistency',
    'assists_consistency',
    'minutes_consistency',
    'max_goals_game',
    'max_assists_game',
    'min_minutes_game',
    'median_minutes',
    'goal_scoring_games',
    'assist_games',
    'xg_consistency',
    'xa_consistency',
    'median_xg_game',
    'median_xa_game',
    'shots_consistency',
    'max_shots_game',
    'saves_consistency',
    'max_saves_game',
    'tackles_consistency',
    'median_tackles_game',
    'interceptions_consistency',
    'median_interceptions_game',
    
    # STREAKS & PATTERNS 
    'max_goal_streak',
    'max_clean_sheet_streak',
    'goal_scoring_rate',
    'clean_sheet_rate',
    'explosive_potential',
    'floor_performance',
    'ceiling_performance',
    
    # SEASONAL TRENDS 
    'goals_first_half',
    'assists_first_half',
    'minutes_played_first_half',
    'goals_second_half',
    'assists_second_half',
    'minutes_played_second_half',
    'goals_trend',
    'assists_trend',
    'minutes_trend',
    
    # FPL-SPECIFIC FEATURES 
    'penalties_order_last_season',
    'total_points_last_season',
    'form_last_season',
    'ownership_last_season',
    'value_per_point',
    'points_per_million',
    'differential_potential',
    'form_momentum',
    'price_momentum',
    'form_vs_season',
    
    # EFFICIENCY & PERFORMANCE GAPS
    'xg_efficiency',
    'xa_efficiency',
    'fixture_adjusted_xg',
    'fixture_adjusted_xa',
    'xg_overperformance',
    'xa_overperformance',
    'combined_overperformance',
    'returns_consistency',
    
    # SHOT QUALITY & CONVERSION
    'shot_conversion_rate',
    'shot_accuracy',
    'shot_quality',
    
    # TEAM DYNAMICS
    'goal_share',
    'assist_share',
    'xg_share',
    'xa_share',
    'team_involvement',
    'goals_per_90_team_total',
    'assists_per_90_team_total',
    'xg_per_90_team_total',
    'xa_per_90_team_total',
    
    # POSITION-SPECIFIC SCORES
    'goal_threat_score',
    'creativity_score',
    'defensive_score',
    'attacking_defender_score',
    'gk_performance_score',
    'clean_sheet_potential',
    'set_piece_threat',
    'bonus_potential',
    'team_form_impact',
    
    # VOLATILITY & RISK
    'performance_volatility',
    'high_ceiling_low_floor',
    'injury_adjusted_points',
    'risk_adjusted_value',
    
    # OWNERSHIP & TEMPLATE ANALYSIS
    'is_template',
    'is_differential',
    'ownership_tier',
    
    # VALUE & PRICING
    'cost_vs_position_avg',
    'value_tier',
    
    # MATCHUP ANALYSIS
    'vs_similar_elo_performance',
    
    # BONUS POINTS SYSTEM 
    'bps_attacking',
    'bps_defensive',
    'bps_passing',
    'estimated_bps',
    
    # CAPTAINCY & STRATEGY
    'captaincy_score',
    'early_season_boost',
    
    # PLAYING STYLE
    'possession_player',
    'direct_player',
    'aerial_threat',
    
    # POSITION ENCODING
    'pos_DEF',
    'pos_FWD',
    'pos_GKP',
    'pos_MID'
]