#!/usr/bin/env python3
import csv
import json
from collections import Counter

def find_unmatched_materials():
    # Read the materials data CSV
    materials_data = []
    with open('materials_data.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            materials_data.append(row['material'].strip())

    # Read the index JSON
    with open('index.json', 'r', encoding='utf-8') as jsonfile:
        index_data = json.load(jsonfile)

    # Find unmatched materials (where term is null)
    unmatched_materials = []
    for material, data in index_data.items():
        if data['term'] is None:
            unmatched_materials.append(material)

    # Count occurrences of each unmatched material in the CSV
    material_counts = Counter()
    for material in materials_data:
        if material in unmatched_materials:
            material_counts[material] += 1

    # Sort by count (descending)
    sorted_counts = sorted(material_counts.items(), key=lambda x: x[1], reverse=True)

    # Write results to CSV
    with open('unmatched_materials_counts.csv', 'w', encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['material', 'count'])
        for material, count in sorted_counts:
            writer.writerow([material, count])

    print(f"Found {len(sorted_counts)} unmatched materials")
    print(f"Results written to unmatched_materials_counts.csv")

if __name__ == "__main__":
    find_unmatched_materials()