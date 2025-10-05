# src/team_optimizer.py
import pandas as pd
import pulp

def build_optimal_squad(predictions_df: pd.DataFrame, budget: float = 100.0) -> pd.DataFrame:
    print(f"\n--- Starting Squad Optimization for £{budget}m ---")
    
    # Clean the data first
    df_clean = predictions_df.dropna(subset=['player_id', 'predicted_points', 'now_cost', 'position', 'team_id']).copy()
    
    print(f"Position distribution: {df_clean['position'].value_counts().to_dict()}")
    
    prob = pulp.LpProblem("FPL_Squad_Optimization", pulp.LpMaximize)
    players = df_clean.to_dict('records')
    player_vars = {p['player_id']: pulp.LpVariable(f"player_{p['player_id']}", cat='Binary') for p in players}
    
    # Maximize predicted points
    prob += pulp.lpSum([p['predicted_points'] * player_vars[p['player_id']] for p in players]), "TotalPoints"
    
    # Budget constraint (convert to 10x to handle decimals properly)
    prob += pulp.lpSum([p['now_cost'] * 10 * player_vars[p['player_id']] for p in players]) <= budget * 10, "TotalCost"
    
    # Squad size constraint
    prob += pulp.lpSum(player_vars.values()) == 15, "TotalPlayers"
    
    # Position constraints
    prob += pulp.lpSum([player_vars[p['player_id']] for p in players if p['position'] == 'GKP']) == 2, "GK"
    prob += pulp.lpSum([player_vars[p['player_id']] for p in players if p['position'] == 'DEF']) == 5, "DEF"
    prob += pulp.lpSum([player_vars[p['player_id']] for p in players if p['position'] == 'MID']) == 5, "MID"
    prob += pulp.lpSum([player_vars[p['player_id']] for p in players if p['position'] == 'FWD']) == 3, "FWD"
    
    # Team constraint (max 3 players per team)
    for team_id in df_clean['team_id'].unique():
        if pd.notna(team_id):
            prob += pulp.lpSum([player_vars[p['player_id']] for p in players if p['team_id'] == team_id]) <= 3, f"Team_{int(team_id)}"
    
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    
    if prob.status != pulp.LpStatusOptimal:
        print(f"Warning: Optimization status: {pulp.LpStatus[prob.status]}")
        if prob.status == pulp.LpStatusInfeasible:
            print("Problem is infeasible - no valid squad can be formed within constraints")
            print("This might be due to:")
            print("- Not enough players in certain positions")
            print("- Budget too restrictive for minimum squad requirements")
            
            # Show cheapest possible squad by position
            cheapest_by_pos = df_clean.groupby('position')['now_cost'].nsmallest(6).reset_index()
            print("\nCheapest players by position:")
            print(cheapest_by_pos)
            
            return pd.DataFrame()  
    
    squad_ids = [p['player_id'] for p in players if player_vars[p['player_id']].value() == 1]
    optimal_squad = df_clean[df_clean['player_id'].isin(squad_ids)].copy()
    
    print("--- Optimal Squad Found ---")
    print(f"Predicted Points: {optimal_squad['predicted_points'].sum():.2f}")
    print(f"Cost: £{optimal_squad['now_cost'].sum():.1f}m")
    
    if optimal_squad['now_cost'].sum() > budget:
        print(f"Warning: Squad exceeds budget by £{optimal_squad['now_cost'].sum() - budget:.1f}m")
    
    return optimal_squad