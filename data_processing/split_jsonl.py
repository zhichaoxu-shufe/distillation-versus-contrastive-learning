import argparse
import os

def split_jsonl(input_file, output_dir, num_splits=8):
    # Read all lines
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    total_lines = len(lines)
    split_size = total_lines // num_splits
    remainder = total_lines % num_splits

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    start = 0
    for i in range(num_splits):
        # Distribute remainder across the first few files
        end = start + split_size + (1 if i < remainder else 0)
        split_lines = lines[start:end]
        output_file = os.path.join(output_dir, f'rank.train_split_{i + 1}.jsonl')
        with open(output_file, 'w', encoding='utf-8') as out_f:
            out_f.writelines(split_lines)
        print(f'Wrote {len(split_lines)} lines to {output_file}')
        start = end

def main():
    parser = argparse.ArgumentParser(description='Split a JSONL file into multiple smaller JSONL files.')
    parser.add_argument('--input_file', help='Path to the input JSONL file')
    parser.add_argument('--output_dir', help='Directory where split files will be saved')
    args = parser.parse_args()

    split_jsonl(args.input_file, args.output_dir)

if __name__ == '__main__':
    main()
