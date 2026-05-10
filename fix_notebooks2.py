import json
import glob

def fix():
    for f in glob.glob('notebooks/*.ipynb'):
        with open(f, 'r', encoding='utf-8') as file:
            nb = json.load(file)
            
        modified = False
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'code':
                source = cell.get('source', [])
                for i in range(len(source)):
                    if 'from IPython.display import display' in source[i] and not source[i].endswith('\n'):
                        source[i] = source[i] + '\n'
                        modified = True
                    # Also, if the previous line doesn't end with newline, we must add it.
                    if 'from IPython.display import display' in source[i] and i > 0:
                        if not source[i-1].endswith('\n'):
                            source[i-1] = source[i-1] + '\n'
                            modified = True
                            
                # Also handle the specific case where they were concatenated on the same line
                for i in range(len(source)):
                    if "print('Loaded ✅')from" in source[i]:
                        source[i] = source[i].replace("print('Loaded ✅')from", "print('Loaded ✅')\nfrom")
                        modified = True
                    if "import pandas as pdfrom" in source[i]:
                        source[i] = source[i].replace("import pandas as pdfrom", "import pandas as pd\nfrom")
                        modified = True
                        
        if modified:
            with open(f, 'w', encoding='utf-8') as file:
                json.dump(nb, file, indent=1)
            print(f"Fixed {f}")

if __name__ == '__main__':
    fix()
