from pathlib import Path
import sys

TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK.parent))
from factory_expert import main

if __name__ == '__main__':
    main(TASK)
