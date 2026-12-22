#!/bin/sh
set -e
cd "$(dirname "$0")"
if [ "$(uname)" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then
  echo "Apple's command line tools are needed to compile the solver. Finish the installer that opens, then rerun."; xcode-select --install; exit 1
fi
command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "Python 3.9 or newer required"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -c "from blockparty import native; native.build(force=True); print('solver compiled')"
chmod +x bp
.venv/bin/python -m pytest -q tests
echo "Installed. Next: ./bp doctor"
