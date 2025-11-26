#!/usr/bin/env python3
"""
Script to convert hypnogram text files to CSV format.

This script reads a hypnogram text file containing sleep stage symbols
(W, N1, N2, N3, REM) and converts it to a CSV file with:
- timestamp: starting from 0, incrementing by 30 seconds for each epoch
- psg: the sleep stage symbol

Usage:
    python hypnogram_to_csv.py input_file.txt [output_file.csv]
"""

import re
import csv
import sys
import argparse
from pathlib import Path


def parse_hypnogram(text):
    """
    Parse hypnogram text into individual sleep stage symbols.
    
    Args:
        text (str): Raw hypnogram text containing sleep stage symbols
        
    Returns:
        list: List of sleep stage symbols (W, N1, N2, N3, REM)
    """
    # Define the valid sleep stage symbols
    valid_symbols = {'W', 'N1', 'N2', 'N3', 'REM'}
    
    # Use regex to find all occurrences of valid symbols
    # Pattern matches: W, N1, N2, N3, or REM
    pattern = r'(W|N1|N2|N3|REM)'
    
    # Find all matches in the text
    symbols = re.findall(pattern, text)
    
    return symbols


def hypnogram_to_csv(input_file, output_file=None):
    """
    Convert hypnogram text file to CSV format.
    
    Args:
        input_file (str or Path): Path to input hypnogram text file
        output_file (str or Path, optional): Path to output CSV file.
                                           If None, uses input filename with .csv extension
    """
    input_path = Path(input_file)
    
    # Read the hypnogram file
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file '{input_file}': {e}")
        sys.exit(1)
    
    # Parse the hypnogram symbols
    symbols = parse_hypnogram(text)
    
    if not symbols:
        print("Warning: No valid sleep stage symbols found in the file.")
        return
    
    # Generate output filename if not provided
    if output_file is None:
        output_file = input_path.with_suffix('.csv')
    else:
        output_file = Path(output_file)
    
    # Create CSV data
    csv_data = []
    for i, symbol in enumerate(symbols):
        timestamp = i * 30  # Each epoch is 30 seconds
        csv_data.append([timestamp, symbol])
    
    # Write to CSV file
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            # Write header
            writer.writerow(['timestamp', 'psg'])
            # Write data
            writer.writerows(csv_data)
        
        print(f"Successfully converted '{input_file}' to '{output_file}'")
        print(f"Total epochs: {len(symbols)}")
        print(f"Duration: {(len(symbols) - 1) * 30} seconds ({(len(symbols) - 1) * 30 / 3600:.2f} hours)")
        
        # Print summary of sleep stages
        stage_counts = {}
        for symbol in symbols:
            stage_counts[symbol] = stage_counts.get(symbol, 0) + 1
        
        print("\nSleep stage distribution:")
        for stage, count in sorted(stage_counts.items()):
            percentage = (count / len(symbols)) * 100
            print(f"  {stage}: {count} epochs ({percentage:.1f}%)")
            
    except Exception as e:
        print(f"Error writing to file '{output_file}': {e}")
        sys.exit(1)


def main():
    """Main function to handle command line arguments and run the conversion."""
    parser = argparse.ArgumentParser(
        description="Convert hypnogram text files to CSV format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python hypnogram_to_csv.py sleepinterval1_hypnogram.txt
  python hypnogram_to_csv.py input.txt output.csv
  
Sleep stage symbols:
  W   - Wake
  N1  - Non-REM Stage 1
  N2  - Non-REM Stage 2  
  N3  - Non-REM Stage 3 (Deep Sleep)
  REM - REM Sleep
        """
    )
    
    parser.add_argument('input_file', help='Input hypnogram text file')
    parser.add_argument('output_file', nargs='?', help='Output CSV file (optional)')
    
    args = parser.parse_args()
    
    # Convert the hypnogram
    hypnogram_to_csv(args.input_file, args.output_file)


if __name__ == '__main__':
    main()
