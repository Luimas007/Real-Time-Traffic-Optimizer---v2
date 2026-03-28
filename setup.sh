#!/bin/bash
echo "=== TrafficIQ Setup ==="
python3 -m pip install -r requirements.txt
echo ""
echo "=== Starting Server ==="
python3 app.py
