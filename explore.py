import os, json
from collections import Counter

TIERS = [
    r"C:\Users\suhas\Downloads\geotiffs\tier1",
    r"C:\Users\suhas\Downloads\geotiffs\tier3"
]

counts = Counter()
for folder in TIERS:
    labels_path = os.path.join(folder, "labels")
    for file in os.listdir(labels_path):
        if file.endswith(".json"):
            with open(os.path.join(labels_path, file)) as f:
                data = json.load(f)
                for feat in data['features']['lng_lat']:
                    if feat['properties'].get('feature_type') == 'building':
                        subtype = feat['properties'].get('subtype')
                        counts[subtype] += 1

print("\nSubtype counts found:")
for k, v in counts.items():
    print(f"{k}: {v}")
