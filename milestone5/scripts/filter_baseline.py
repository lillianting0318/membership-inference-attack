import pandas as pd
from datasets import load_dataset

def generate_metadata_baseline(
    dataset_id="UBC-SLIME/colx585_group_project_data",
    split="test",  # Make sure this matches the actual test split name in the dataset
    output_csv="metadata_baseline_submission.csv",
    member_prefix="cauldron_ln"
):
    print(f"Loading '{split}' split from {dataset_id}...")
    
    # 1. Load the dataset
    try:
        ds = load_dataset(dataset_id, split=split)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Extract just the IDs (we don't need images or text)
    ids = ds['id']
    predictions = []

    print(f"Applying metadata filter (prefix: '{member_prefix}')...")
    
    # 2 & 3. Check what it starts with and assign 1.0 or 0.0
    for sample_id in ids:
        if str(sample_id).startswith(member_prefix):
            predictions.append(1.0)
        else:
            predictions.append(0.0)

    # 4. Output to .csv
    print(f"Saving predictions to {output_csv}...")
    df = pd.DataFrame({
        'id': ids,
        'is_member': predictions
    })
    
    df.to_csv(output_csv, index=False)

    # Print a quick summary so you know it worked
    total_members = sum(predictions)
    total_non_members = len(predictions) - total_members
    
    print("\n--- Baseline Summary ---")
    print(f"Total samples processed: {len(ids)}")
    print(f"Predicted Members (1.0): {int(total_members)}")
    print(f"Predicted Non-Members (0.0): {int(total_non_members)}")
    print("Done!")

if __name__ == "__main__":
    generate_metadata_baseline()