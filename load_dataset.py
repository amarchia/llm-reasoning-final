import csv
import numpy as np
import subprocess
import json
import re

# Load the data
file_path = 'data.csv'

def load_csv_to_numpy_array(file_path):
    data = []
    
    with open(file_path, 'r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        
        # Read all rows
        for row in reader:
            data.append(row)
    
    return np.array(data)

# Load using numpy
numpy_data = load_csv_to_numpy_array(file_path)

def query_ollama(prompt):
    """Query Ollama with the given prompt"""
    try:
        # Run ollama command to query the model
        result = subprocess.run(
            ['ollama', 'run', 'qwen3:4b-instruct', prompt],
            capture_output=True,
            text=True,
            timeout=60  # 60 second timeout
        )
        
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return f"Error: {result.stderr}"
    except Exception as e:
        return f"Exception occurred: {str(e)}"

def extract_answers(response_text):
    """Extract A, B, or C answers from Ollama's response"""
    # Look for A, B, or C in the response (case insensitive)
    answer_pattern = r'[ABC]'
    matches = re.findall(answer_pattern, response_text.upper())
    
    if len(matches) >= 2:
        return matches[0], matches[1]  # Return first two answers found
    elif len(matches) == 1:
        return matches[0], None  # Only one answer found
    else:
        return None, None  # No answers found

def create_warehouse_prompt(scenario, question1, answer1, question2, answer2):
    """Create the formatted prompt for Ollama"""
    prompt = f"""There are two warehouse workers: John and Liz. There are three rooms in the warehouse: A (the entrance), B (the storage room), and C (staff room). There are three items: a loaf of bread, a key, and a box of widgets.

{scenario}

Question 1: {question1}
Answer with only the single letter A, B, C, or D. Where A (the entrance), B (the storage room), C (staff room), D (Uncertain). Return only the letter without explanation.

Question 2: {question2}
Answer with only the single letter A, B, C, or D. Where A (the entrance), B (the storage room), C (staff room), D (Uncertain). Return only the letter without explanation."""
    
    return prompt

def main():
    print("Starting Ollama querying script with accuracy evaluation...")
    
    total_questions = 0
    correct_answers = 0
    
    # Process each row in the dataset
    for i, row in enumerate(numpy_data):
        if len(row) >= 5:  # Ensure we have enough data
            scenario = row[0]
            question1 = row[1]
            answer1 = row[2]
            question2 = row[3]
            answer2 = row[4]
            
            # Create the prompt
            prompt = create_warehouse_prompt(scenario, question1, answer1, question2, answer2)
            
            print(f"\n--- Processing Row {i+1} ---")
            print(f"Scenario: {scenario}")
            print(f"Question 1: {question1}")
            print(f"True Answer 1: {answer1}")
            print(f"Question 2: {question2}")
            print(f"True Answer 2: {answer2}")
            
            # Query Ollama
            print("\nQuerying Ollama...")
            response = query_ollama(prompt)
            
            print(f"\nOllama Response:\n{response}")
            
            # Extract answers from Ollama's response
            ollama_answer1, ollama_answer2 = extract_answers(response)
            
            if ollama_answer1:
                print(f"Extracted Answer 1: {ollama_answer1}")
                total_questions += 1
                if ollama_answer1 == answer1:
                    print("✓ Correct!")
                    correct_answers += 1
                else:
                    print("✗ Incorrect")
            else:
                print("No valid answer found for Question 1")
            
            if ollama_answer2:
                print(f"Extracted Answer 2: {ollama_answer2}")
                total_questions += 1
                if ollama_answer2 == answer2:
                    print("✓ Correct!")
                    correct_answers += 1
                else:
                    print("✗ Incorrect")
            else:
                print("No valid answer found for Question 2")
    
    # Print final accuracy
    if total_questions > 0:
        accuracy = (correct_answers / total_questions) * 100
        print(f"\n=== FINAL RESULTS ===")
        print(f"Total questions answered: {total_questions}")
        print(f"Correct answers: {correct_answers}")
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print("\nNo valid answers were extracted from the responses.")

if __name__ == "__main__":
    main()
