import ollama
import pandas as pd # Import pandas
import json
import os
from collections import defaultdict

# --- Configuration ---
csv_path = "/home/lasse/repos/Werkblattscience/data/werkblätter/mappedWerkblätter.csv"
output_folder = "/home/lasse/repos/Werkblattscience/data/werkblätter/copies"
os.makedirs(output_folder, exist_ok=True)

# Cache to store already processed texts
cache = {}

# Cache file path
cache_filename = os.path.join(output_folder, "processing_cache.json")

# Batch processing variables
batch_size = 100
current_batch = []
batch_counter = 0

instruction_template = """You are a digital curator finding used materials in the process of copymaking for the creation of the Form, Kapsel and Kopie from text entries.
Convert the following text into a JSON with the keys "Formmaterial", "Kapselmaterial" and "Kopiematerial" and as values arrays of the materials used for them.
Return ONLY the JSON array, no explanation or markdown. No further nested content, just one array per defined key. If there is no information for one key, return an empty array for it.
Typical terms for Formmaterial: Form, abgeformt
Typical terms for Kapselmaterial: Kapsel aus
Typical terms for Kopiematerial: ausgegossen, Ausguss, Kopie
ExampleInput: "mit Silikonkautschuk abgeformt + mit Palatal ausgegossen"
ExampleOutput: {{"Formmaterial": ["Silikonkautschuk"],material": [], "Kopiematerial": ["Palatal"]}}
ExampleInput:  "Silikonformen mit Elastosil 4503/3500 und Gipskapsel, je 1 Kopie mit Polyesterharz und Bronzepulver hergestellt. "
ExampleOutput: {{ "Formmaterial ": [ "Elastosil 4503/3500 "],  "Kapselmaterial ": [ "Gips "],  "Kopiematerial ": [ "Polyesterharz ",  "Bronzepulver "]}}
ExampleInput: "Silikonform mit Elastosil 4503/3500 und Multidurkapsel, Kopie aus Biresin LM"
ExampleOutput: {{"Formmaterial": ["Elastosil 4503/3500"], "Kapselmaterial": ["Multidur"], "Kopiematerial": ["Biresin LM"]}}
ExampleInput: "Henkel und Gefäß separat abgeformt, Galvanoform mit Wacker 4503 erstellt, Kapsel Biresin LM"
ExampleOutput: {{"Formmaterial": ["Wacker 4503"], "Kapselmaterial": ["Biresin LM"], "Kopiematerial": []}}
ExampleInput: "Form: Nedsil 25/Gipskapsel"
ExampleOutput: {{"Formmaterial": ["Nedsil 25"], "Kapselmaterial": ["Gips"], "Kopiematerial": []}}
ExampleInput: "Ausguss: AH 100"
ExampleOutput: {{"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": ["AH 100"]}}
ExampleInput: "Form: Gießmasse 56 + Wacker 533.Ausguss: mit Zinnbronzepulver"
ExampleOutput: {{"Formmaterial": ["Gießmasse 56", "Wacker 533"], "Kapselmaterial": [], "Kopiematerial": ["Zinnbronzepulver"]}}
ExampleInput: "Glavanoform mit Silikon und Palatalkapsel"
ExampleOutput: {{"Formmaterial": ["Silikon"], "Kapselmaterial": ["Palatal"], "Kopiematerial": []}}
ExampleInput: "Alte Gipskopie abgeformt und Kunstharzkopie erstellt, siehe Bericht."
ExampleOutput: {{"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": ["Kunstharz"]}} # hier ist eine bereits vorhandene Gipskopie Grundlage für die Herstellung der Form. Das Material aus dem die Form hergestellt wird, ist jedoch nicht genannt...
ExampleInput: "Galvanoplastische Kopie aus Kupfer angefertigt, elektrolytisch vernickelt und versilbert"
ExampleOutput: {{"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": ["Kupfer"]}}
ExampleInput: "Galvanoplastische Kopie aus Kupfer angefertigt, als Rückseite Kupferblech aufgelötet, elektrolytisch vernickelt und vergoldet"
ExampleOutput: {{"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": ["Kupfer"]}} # Die Kopie wurde mit dem Material Kupfer hergestellt ("aus Kupfer"), Materialien, die bei der weiteren Bearbeitung genannt werden ("Kupferblech aufgelötet, elektrolytisch vernickelt und vergoldet") sind nicht relevant
Input: {gegenstand}
"""

def save_cache():
    """Save the current cache to the cache file"""
    with open(cache_filename, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

def load_cache():
    """Load the cache from the cache file if it exists"""
    global cache
    if os.path.exists(cache_filename):
        with open(cache_filename, 'r', encoding='utf-8') as f:
            cache = json.load(f)

def process_text(text, year):
    """Process a text using Ollama and cache results"""
    # Check if we've already processed this text
    if text in cache:
        print(f"Using cached result for: {text[:50]}...")
        return cache[text]
    
    # Send prompt to Ollama
    response = ollama.chat(
        model='ministral-3',
        messages=[
            {
                'role': 'user',
                'content': instruction_template.format(gegenstand=text)
            }
        ]
    )

    try: # Moved the try block to wrap the API call and JSON processing
        # Extract the JSON response
        json_response = response['message']['content'].strip()

        # Clean up the response to ensure it's valid JSON
        # Remove any markdown formatting or extra text
        if json_response.startswith('```json'):
            json_response = json_response[7:]  # Remove ```json
        if json_response.endswith('```'):
            json_response = json_response[:-3]  # Remove ```

        # Additional cleanup for common issues
        # Remove any leading/trailing quotes that might have been added
        # Fixed the syntax error: Properly closed strip() and added the debug print on its own line
        json_response = json_response.strip(' "\'')

        # Parse the JSON
        result = json.loads(json_response)

        # Validate that the result has the expected keys
        expected_keys = ["Formmaterial", "Kapselmaterial", "Kopiematerial"] # Corrected keys
        for key in expected_keys:
            if key not in result:
                result[key] = []

        # Cache the result
        cache[text] = result
        
        # Save the cache immediately after adding a new entry
        save_cache()

        print(f"Processed: {text[:50]}... ")
        return result

    except json.JSONDecodeError as e:
        print(f"JSON decode error processing text: {e}")
        print(f"Problematic JSON response: {json_response}")
        print(f"Original text: {text}")
        # Return empty result in case of JSON parsing error
        return {"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": []}
    except Exception as e:
        print(f"Error processing text: {e}")
        print(f"Problematic text: {text}")
        # Return empty result in case of other errors
        return {"Formmaterial": [], "Kapselmaterial": [], "Kopiematerial": []}

def save_batch(batch_data, batch_number, year):
    """Save a batch of results to a JSON file"""
    filename = f"batch_{batch_number}_{year}.json"
    filepath = os.path.join(output_folder, filename) # Use the global variable

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(batch_data, f, ensure_ascii=False, indent=2)

    print(f"Saved batch {batch_number} with {len(batch_data)} items to {filename}")

def main():
    global batch_counter, current_batch # Declare globals used inside main

    # Load existing cache if it exists
    load_cache()
    print(f"Loaded cache with {len(cache)} entries.")

    # --- Load CSV using pandas ---
    df = pd.read_csv(csv_path, dtype=str) # Read all columns as strings to avoid type inference issues

    # Print column names to confirm exact names in your CSV
    print("Available columns in the CSV:")
    print(df.columns.tolist())
    print("-" * 80)

    # Filter rows based on Arbeitsstation
    # Adjust column names here as well, removing trailing spaces if they don't exist in the file
    filtered_df = df[df['Arbeitsstation'].isin(["Ausformen", "Abformen", "Nachbilden"])] # Removed spaces

    print(f"Processing {len(filtered_df)} rows...")

    # Iterate through the filtered DataFrame
    for index, row in filtered_df.iterrows():
        # Access columns using pandas syntax, correcting for potential trailing spaces
        freitext_raw = row.get('Freitext', '') # Removed space - adjust if your CSV column name differs
        beginn_raw = row.get('Beginn', '')     # Removed space - Get raw value first

        # --- Handle potential NaN (missing) values for 'Beginn' ---
        # Pandas represents missing string values as float 'nan'. Check for it.
        if pd.isna(beginn_raw):
            print(f"Skipping row {index} due to missing 'Beginn' value.")
            continue # Skip this iteration if Beginn is NaN
        else:
            year = str(beginn_raw).split("-")[0] # Convert to string just in case, then split

        # --- Handle potential NaN (missing) values for 'Freitext' ---
        if pd.isna(freitext_raw):
            print(f"Skipping row {index} due to missing 'Freitext' value.")
            continue # Skip this iteration if Freitext is NaN
        else:
            freitext = str(freitext_raw) # Ensure it's a string if it wasn't NaN

        # Process the text
        result = process_text(freitext, year)

        # Print input and output
        print(f"Input: {freitext}")
        print(f"Output: {result}")
        print("-" * 80)

        # Add to current batch
        current_batch.append({
            "input": freitext,
            "output": result,
            "year": year
        })

        # Check if batch is complete
        if len(current_batch) >= batch_size:
            batch_counter += 1
            save_batch(current_batch, batch_counter, year)
            current_batch = []

    # Save remaining items in the last batch
    if current_batch:
        batch_counter += 1
        # Use the year from the last processed row, or default if the loop didn't run
        final_year = year if 'year' in locals() else "unknown"
        save_batch(current_batch, batch_counter, final_year)

    # Save the cache one final time at the end
    save_cache()

    print(f"Cache saved to {cache_filename}")
    print("Processing complete!")

if __name__ == "__main__":
    main()