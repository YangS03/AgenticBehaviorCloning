# KG-TEST-001 Some unit tests fail on Windows

Nine unit tests give another result on Windows than on Linux: six measure the size of text files, which changes with Windows line endings, and three depend on exact timing.

**Workaround.** Compare a Windows run with an unchanged checkout on the same machine.
