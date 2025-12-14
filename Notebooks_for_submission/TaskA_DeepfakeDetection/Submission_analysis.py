import pandas as pd
import os

def compare_submissions(*files):
    """
    Compare multiple CSV submission files.
    Prints indices where the predictions differ and their respective values.
    """
    dfs = [pd.read_csv(f) for f in files]
    n = len(dfs[0])
    
    # Check if all files have same length
    for df in dfs:
        if len(df) != n:
            raise ValueError("All submission files must have the same number of rows.")
    
    diffs = []
    for i in range(n):
        rows = [df.iloc[i].values for df in dfs]
        if not all((rows[0] == r).all() for r in rows[1:]):
            diffs.append((i, rows))
    
    return diffs

if __name__ == "__main__":
    base_dir = "C:/MachineLearning/Comsys6/TaskA_DeepfakeDetection/Submissionfiles"
    
    files = [
        os.path.join(base_dir, "ensemble_submission.csv"),
        os.path.join(base_dir, "h3submission.csv"),
        os.path.join(base_dir, "h2submission.csv"),
        os.path.join(base_dir, "submission.csv"),
    ]
    
    diffs = compare_submissions(*files)
    for index, rows in diffs:
        print(f"Difference at index {index}:")
        for j, row in enumerate(rows):
            print(f"  File{j+1}: {row}")
        print()
    
    print(f"Total differences: {len(diffs)}")
