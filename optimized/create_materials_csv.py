#!/usr/bin/env python3
"""
CSV Generation Script for Material Data

Processes JSON files from Werkblattscience/data/werkblätter/copies/
and creates a structured CSV with year, material, and materialcategory columns.
"""

import json
import os
import csv
import glob
from pathlib import Path

def create_materials_csv():
    """
    Create CSV from JSON files containing material data.
    """
    # Input and output paths
    json_folder = "/home/mempellaenger/repos/Werkblattscience/data/werkblätter/copies/"
    output_csv = "materials_data.csv"

    # Collect all JSON files except processing_cache.json
    json_files = glob.glob(os.path.join(json_folder, "*.json"))
    json_files = [f for f in json_files if not f.endswith("processing_cache.json")]

    print(f"Found {len(json_files)} JSON files to process")

    # Prepare CSV data
    csv_data = []
    csv_data.append(["year", "material", "materialcategory"])

    # Process each JSON file
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for entry in data:
                year = entry.get("year", "")

                # Process each material category
                output_data = entry.get("output", {})
                if not output_data:
                    continue

                # Formmaterial
                form_materials = output_data.get("Formmaterial", [])
                for material in form_materials:
                    if material:  # Skip empty strings
                        csv_data.append([year, material, "Formmaterial"])

                # Kapselmaterial
                kapsel_materials = output_data.get("Kapselmaterial", [])
                for material in kapsel_materials:
                    if material:  # Skip empty strings
                        csv_data.append([year, material, "Kapselmaterial"])

                # Kopiematerial
                kopie_materials = output_data.get("Kopiematerial", [])
                for material in kopie_materials:
                    if material:  # Skip empty strings
                        csv_data.append([year, material, "Kopiematerial"])

        except Exception as e:
            print(f"Error processing {json_file}: {e}")

    # Write CSV file
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(csv_data)

    print(f"CSV file created: {output_csv} with {len(csv_data)-1} material entries")
    return output_csv

if __name__ == "__main__":
    create_materials_csv()