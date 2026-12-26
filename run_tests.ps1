# Local development
$env:PYTHONPATH = "$PSScriptRoot\src"
& "D:\embodied\real2sim\.venv\Scripts\python.exe" -m pytest -q "$PSScriptRoot\tests"
