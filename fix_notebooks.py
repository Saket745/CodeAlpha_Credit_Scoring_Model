import json
import glob

def fix_notebooks():
    modified_count = 0
    for nb_file in glob.glob('notebooks/*.ipynb'):
        with open(nb_file, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        modified = False
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'code':
                source = cell.get('source', [])
                if any('import pandas' in line for line in source):
                    if not any('from IPython.display import display' in line for line in source):
                        for i, line in enumerate(source):
                            if 'import pandas' in line:
                                source.insert(i+1, 'from IPython.display import display\n')
                                modified = True
                                break
        
        if modified:
            with open(nb_file, 'w', encoding='utf-8') as f:
                json.dump(nb, f, indent=1)
            modified_count += 1
            
    print(f"Fixed {modified_count} notebooks.")

if __name__ == '__main__':
    fix_notebooks()
