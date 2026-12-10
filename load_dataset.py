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
            ['ollama', 'run', 'qwen3.8:27b', prompt],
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

def extract_answers_from_json(response_text):
    """Extract answers from JSON response"""
    try:
        # Try to parse the entire response as JSON
        if response_text.strip().startswith('{'):
            # If it's already a JSON object, parse directly
            data = json.loads(response_text)
        else:
            # If it's not JSON but might contain JSON in text, try to extract JSON part
            # Look for JSON content between curly braces
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
            else:
                return None, None
        
        # Extract answers from the JSON structure
        answer1 = None
        answer2 = None
        
        # Check for common JSON field names
        if 'answer1' in data:
            answer1 = data['answer1']
        elif 'question1_answer' in data:
            answer1 = data['question1_answer']
        elif 'q1' in data:
            answer1 = data['q1']
        elif 'A' in data:
            answer1 = data['A']
        elif 'B' in data:
            answer1 = data['B']
        elif 'C' in data:
            answer1 = data['C']
            
        if 'answer2' in data:
            answer2 = data['answer2']
        elif 'question2_answer' in data:
            answer2 = data['question2_answer']
        elif 'q2' in data:
            answer2 = data['q2']
        elif 'D' in data:
            answer2 = data['D']
            
        return answer1, answer2
        
    except json.JSONDecodeError as e:
        # If JSON parsing fails, try to extract answers the old way
        print(f"JSON parsing failed: {e}")
        # Fall back to the original regex approach for extraction
        answer_pattern = r'[ABCD]'
        matches = re.findall(answer_pattern, response_text.upper())
        
        if len(matches) >= 2:
            return matches[0], matches[1]
        elif len(matches) == 1:
            return matches[0], None
        else:
            return None, None

def evaluate_with_reevaluation(prompt, original_answer1, original_answer2, original_response):
    """Re-evaluate answers if either is 'D' - only one re-evaluation allowed"""
    # Check if any answer is 'D'
    if original_answer1 == 'D' or original_answer2 == 'D':
        # Prepare re-evaluation prompt
        reevaluation_prompt = f"""You are being asked to think more carefully about the following question:
{prompt}

Your previous response was:
{original_response}

In your previous response, you indicated that you were uncertain about one of the answers (you gave a 'D').

Please think about this again and re-evaluate both questions carefully. 
- If you're certain about your answer now, provide it clearly
- If you're still uncertain, state so explicitly

For each question, please give only one answer: A, B, C, or D."""
        
        # Query the model with the re-evaluation prompt
        reevaluation_response = query_ollama(reevaluation_prompt)
        
        # Extract answers from re-evaluation response
        reevaluated_answer1, reevaluated_answer2 = extract_answers_from_json(reevaluation_response)
        
        # Always use the re-evaluated response, even if it still contains 'D'
        # This ensures exactly one re-evaluation per query
        return reevaluated_answer1, reevaluated_answer2, reevaluation_response
    
    return original_answer1, original_answer2, original_response

def create_warehouse_prompt(scenario, question1, answer1, question2, answer2):
    """Create the formatted prompt for Ollama"""
    prompt = f"""There are two warehouse workers: John and Liz. There are three rooms in the warehouse: A (the entrance), B (the storage room), and C (staff room). There are three items: a loaf of bread, a key, and a box of widgets.

{scenario}

Question 1: {question1}
Answer with only the single letter A, B, C, or D. Where A (the entrance), B (the storage room), C (staff room), D (Uncertain). 

Question 2: {question2}
Answer with only the single letter A, B, C, or D. Where A (the entrance), B (the storage room), C (staff room), D (Uncertain).

Please respond in JSON format with two fields:
{{
  "answer1": "A",
  "answer2": "B"
}}

Return only the JSON without any additional text."""
    
    return prompt

def main():
    print("Starting Ollama querying script with accuracy evaluation...")
    
    total_questions_1 = 0
    total_questions_2 = 0
    correct_answers_1 = 0
    correct_answers_2 = 0
    reevaluated_correct_answers_1 = 0
    reevaluated_correct_answers_2 = 0
    reevaluations_performed = 0
    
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
            ollama_answer1, ollama_answer2 = extract_answers_from_json(response)
            
            # Store original answers for re-evaluation tracking
            original_answer1 = ollama_answer1
            original_answer2 = ollama_answer2
            original_response = response
            
            # Check if re-evaluation is needed (if either answer is 'D')
            reevaluated = False
            if ollama_answer1 == 'D' or ollama_answer2 == 'D':
                print("\nRe-evaluating due to uncertain answers...")
                reevaluated_answer1, reevaluated_answer2, reevaluation_response = evaluate_with_reevaluation(
                    prompt, ollama_answer1, ollama_answer2, response)
                
                # Use the re-evaluated answers
                ollama_answer1 = reevaluated_answer1
                ollama_answer2 = reevaluated_answer2
                reevaluated = True
                reevaluations_performed += 1
                print(f"Re-evaluation completed.")
            
            if ollama_answer1:
                print(f"Extracted Answer 1: {ollama_answer1}")
                total_questions_1 += 1
                if ollama_answer1 == answer1:
                    print("Y Correct!")
                    correct_answers_1 += 1
                    # Check if this was re-evaluated and if the re-evaluated answer was correct
                    if reevaluated and ollama_answer1 == answer1:
                        reevaluated_correct_answers_1 += 1
                else:
                    print("N Incorrect")
            else:
                print("No valid answer found for Question 1")
            
            if ollama_answer2:
                print(f"Extracted Answer 2: {ollama_answer2}")
                total_questions_2 += 1
                if ollama_answer2 == answer2:
                    print("Y Correct!")
                    correct_answers_2 += 1
                    # Check if this was re-evaluated and if the re-evaluated answer was correct
                    if reevaluated and ollama_answer2 == answer2:
                        reevaluated_correct_answers_2 += 1
                else:
                    print("N Incorrect")
            else:
                print("No valid answer found for Question 2")
    
    # Print final accuracy
    if total_questions_1 > 0 or total_questions_2 > 0:
        accuracy_1 = (correct_answers_1 / total_questions_1) * 100 if total_questions_1 > 0 else 0
        accuracy_2 = (correct_answers_2 / total_questions_2) * 100 if total_questions_2 > 0 else 0
        reevaluated_accuracy_1 = (reevaluated_correct_answers_1 / total_questions_1) * 100 if total_questions_1 > 0 else 0
        reevaluated_accuracy_2 = (reevaluated_correct_answers_2 / total_questions_2) * 100 if total_questions_2 > 0 else 0
        
        print(f"\n=== FINAL RESULTS ===")
        print(f"Total questions answered (Question 1): {total_questions_1}")
        print(f"Correct answers (Question 1): {correct_answers_1}")
        print(f"Accuracy (Question 1): {accuracy_1:.2f}%")
        print(f"Correct answers (after re-evaluation, Question 1): {reevaluated_correct_answers_1}")
        print(f"Accuracy (after re-evaluation, Question 1): {reevaluated_accuracy_1:.2f}%")
        
        print(f"\nTotal questions answered (Question 2): {total_questions_2}")
        print(f"Correct answers (Question 2): {correct_answers_2}")
        print(f"Accuracy (Question 2): {accuracy_2:.2f}%")
        print(f"Correct answers (after re-evaluation, Question 2): {reevaluated_correct_answers_2}")
        print(f"Accuracy (after re-evaluation, Question 2): {reevaluated_accuracy_2:.2f}%")
        
        print(f"\nRe-evaluations performed: {reevaluations_performed}")
    else:
        print("\nNo valid answers were extracted from the responses.")

if __name__ == "__main__":
    main()