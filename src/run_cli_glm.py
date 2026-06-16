#!/usr/env python
# -*- coding: utf-8 -*-
"""
直接运行 CLI (使用 GLM 模型)
"""
import subprocess
import sys

print("=" * 60)
print("TradingAgents CLI - GLM-4 模型")
print("=" * 60)
print()

# 运行 CLI
subprocess.run([sys.executable, "-m", "cli.main"], cwd=r"D:\TradingAgents-main")
