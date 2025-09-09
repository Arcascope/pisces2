
#!/bin/zsh
source .venv/bin/activate
jupyter lab --no-browser --ServerApp.token='' --ServerApp.password='' --ServerApp.disable_check_xsrf=True --ip=127.0.0.1