import json
from typing import Any

def get_type_name(obj: Any) -> str:
    """Helper function to get the type name of an object."""
    if isinstance(obj, dict):
        return "dict"
    elif isinstance(obj, list):
        return "list"
    elif isinstance(obj, str):
        return "str"
    elif isinstance(obj, int):
        return "int"
    elif isinstance(obj, float):
        return "float"
    elif isinstance(obj, bool):
        return "bool"
    elif obj is None:
        return "null"
    else:
        return type(obj).__name__

def extract_json_format(data: Any, indent: int = 0, prefix: str = "") -> None:
    """Recursively extract and print the structure of a JSON object."""
    indent_str = "  " * indent
    
    if isinstance(data, dict):
        print(f"{indent_str}{prefix}{{")  # Start of dictionary
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                print(f"{indent_str}  {key}: {get_type_name(value)}")
                extract_json_format(value, indent + 1, "")
            else:
                print(f"{indent_str}  {key}: {get_type_name(value)}")
        print(f"{indent_str}}}")  # End of dictionary
    
    elif isinstance(data, list):
        if not data:  # Empty list
            print(f"{indent_str}{prefix}[]")
            return
        print(f"{indent_str}{prefix}[")  # Start of list
        # Analyze the first element to represent the list's structure
        first_item = data[0]
        print(f"{indent_str}  {get_type_name(first_item)}")
        extract_json_format(first_item, indent + 1, "")
        print(f"{indent_str}]")  # End of list
    
    else:
        print(f"{indent_str}{prefix}{get_type_name(data)}")

def print_json_format(json_file: str) -> None:
    """Read a JSON file and print its structure."""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        print(f"Structure of {json_file}:")
        extract_json_format(data)
    except FileNotFoundError:
        print(f"Error: File '{json_file}' not found.")
    except json.JSONDecodeError:
        print(f"Error: '{json_file}' is not a valid JSON file.")
    except Exception as e:
        print(f"Error: Failed to process '{json_file}': {str(e)}")

if __name__ == "__main__":
    # Replace with the path to your JSON file
    json_file_path = "metric/metrics_seq10.json"
    print_json_format(json_file_path)