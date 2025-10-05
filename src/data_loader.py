# src/data_loader.py
import pandas as pd
import re
from .config import SEASON_2024_2025_DIR, CURRENT_SEASON_DIR

def load_data(season_dir, file_name: str) -> pd.DataFrame:
    """General purpose data loader for a specific season directory."""
    
    path = season_dir / file_name / f"{file_name}.csv"
    if not path.exists():
        path = season_dir / f"{file_name}.csv"

    if path.exists():
        return pd.read_csv(path)

    all_gw_dfs = []
    gw_path_base = season_dir / file_name
    if not gw_path_base.is_dir():
        gw_path_base = season_dir / "By Gameweek"
    
    if not gw_path_base.is_dir():
        print(f"ERROR: Could not find data directory for '{file_name}' in '{season_dir}'")
        return pd.DataFrame()
    
    gw_dirs = sorted(
        [p for p in gw_path_base.iterdir() if p.is_dir() and p.name.startswith('GW')],
        key=lambda x: int(re.search(r'\d+', x.name).group())
    )

    for gw_dir in gw_dirs:
        file_path = gw_dir / f"{file_name}.csv"
        if file_path.exists():
            df = pd.read_csv(file_path)
            if 'gameweek' not in df.columns:
                 if gw_path_base.name == 'By Gameweek':
                    df['gameweek'] = int(re.search(r'\d+', gw_dir.name).group())
            all_gw_dfs.append(df)

    if not all_gw_dfs:
        print(f"ERROR: No gameweek files found for '{file_name}' in '{gw_path_base}'")
        return pd.DataFrame()
    
    return pd.concat(all_gw_dfs, ignore_index=True)