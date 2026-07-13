import random
import pandas as pd

# Generate realistic synthetic dataset of 100 rows
num_rows = 100

def generate_realistic_row():
    prev_rating = random.randint(800, 3800)
    total_questions = random.randint(4, 10)
    total_solved = random.randint(1, total_questions)  # at least 1 solved
    not_solved = total_questions - total_solved
    
    # Compute percentile based on solved ratio (plus randomness)
    solved_ratio = total_solved / total_questions
    base_percentile = solved_ratio * 100
    # Add variation: top solvers get very high percentile, others lower
    if solved_ratio == 1:
        percentile = random.uniform(98.0, 99.99999)
    elif solved_ratio >= 0.8:
        percentile = random.uniform(90.0, 98.0)
    elif solved_ratio >= 0.5:
        percentile = random.uniform(60.0, 89.99999)
    else:
        percentile = random.uniform(0.0, 59.99999)
    percentile = round(percentile, 5)
    
    # Determine next rating based on expected performance vs percentile
    # High rating users gain less, lose more; low rating users gain more if they do well
    expected_percentile = (prev_rating / 3800) * 100  # approximate expectation
    performance_diff = percentile - expected_percentile
    # Apply Elo-like adjustment
    delta = performance_diff * 0.3  # scaling factor for change
    # Clamp delta between -200 and +300 for realism
    delta = max(min(delta, 300), -200)
    next_rating = prev_rating + int(delta)
    
    return [prev_rating, total_solved, not_solved, percentile], next_rating

rows = []
targets = []
for _ in range(num_rows):
    x, y = generate_realistic_row()
    rows.append(x)
    targets.append(y)

df_realistic = pd.DataFrame(rows, columns=["prev_rating", "total_solved", "not_solved", "percentile"])
df_realistic.head(), targets[:10]

# Print all rows
print(df_realistic)
print("\nY_train:", targets)

# OR Save as CSV for later use
df_realistic['next_rating'] = targets  # combine X and y
df_realistic.to_csv('realistic_dataset.csv', index=False)
print("\nDataset saved as realistic_dataset.csv")
