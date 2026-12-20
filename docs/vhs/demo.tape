Output docs/assets/demo.gif
Require "make"

Set Shell "bash"
Set FontSize 14
Set Width 1100
Set Height 640
Set Padding 20
Set TypingSpeed 45ms

Type "make lint && make typecheck"
Enter
Sleep 4s

Type ".venv/bin/pytest tests/unit/test_health.py tests/unit/test_langgraph_agent.py"
Enter
Sleep 6s

Type "helm lint deploy/helm/mlops-platform"
Enter
Sleep 3s
